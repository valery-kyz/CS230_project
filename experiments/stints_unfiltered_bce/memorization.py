"""Capacity diagnostic: memorize distinct training lineups with no regularization.

Uses only one prepared training partition. Model, player features, and soft
win/tie/loss targets stay unchanged. No dev/test arrays or metrics are opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .network import StintMLP
from .train import ROOT, digest, load_partition, load_profiles, metrics, read_json, write_json


def validate_config(config):
    for key in ("sample_size", "max_updates", "evaluate_every", "threads"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    seeds = config["initialization_seeds"]
    if (not seeds or len(seeds) != len(set(seeds))
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0
                   for s in [*seeds, config["data_seed"], config["sample_seed"]])):
        raise ValueError("Require distinct initialization seeds and nonnegative integer seeds")
    if config["dropout"] != 0 or config["l2"] != 0:
        raise ValueError("Memorization requires dropout=0 and L2=0")
    for key in ("learning_rate", "max_probability_error", "max_bce_excess"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if config["max_probability_error"] >= .5:
        raise ValueError("Maximum probability error must be below 0.5")


def team_fingerprint(profiles, indices):
    """Hash the actual normalized player-vector multiset, ignoring player order."""
    vectors = sorted(np.ascontiguousarray(profiles[i]).tobytes() for i in indices)
    return hashlib.sha256(b"".join(vectors)).digest()


def select_examples(profiles, train, count, seed):
    """Random sample of unique input matchups, independent of outcome/duration."""
    selected, seen, duplicate, identical = [], set(), 0, 0
    for index in np.random.default_rng(seed).permutation(len(train["target"])):
        home = team_fingerprint(profiles, train["home_indices"][index])
        away = team_fingerprint(profiles, train["away_indices"][index])
        if home == away:
            identical += 1
            continue
        key = tuple(sorted((home, away)))
        if key in seen:
            duplicate += 1
            continue
        seen.add(key)
        selected.append(index)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} distinct, unconstrained matchups available; need {count}")
    positions = np.asarray(selected, dtype=np.int64)
    subset = {key: value[positions] for key, value in train.items()}
    return subset, dict(training_positions=positions.tolist(), duplicate_or_reverse_matchups_skipped=duplicate,
                       identical_home_away_inputs_skipped=identical, unique_matchups=count)


def measure(logits, target, config):
    score = metrics(logits, target)
    y = np.asarray(target, dtype=np.float64)
    probability = np.exp(-np.logaddexp(0., -np.asarray(logits, dtype=np.float64)))
    error = np.abs(probability - y)
    ties, decisive = y == .5, y != .5
    floor = float(ties.mean()) * math.log(2.)
    score.update(theoretical_bce_infimum=floor, bce_excess=max(0., score["bce"] - floor),
        max_probability_error=float(error.max()),
        max_tie_probability_error=float(error[ties].max()) if ties.any() else None,
        max_decisive_probability_error=float(error[decisive].max()) if decisive.any() else None)
    score["passed"] = bool((not decisive.any() or score["decisive_accuracy"] == 1.)
        and score["max_probability_error"] <= config["max_probability_error"]
        and score["bce_excess"] <= config["max_bce_excess"])
    return score


def fit_subset(home, away, target, config, seed, output, *, model_class=StintMLP):
    """Fresh supplied model; full-batch Adam, first pass or best-BCE checkpoint."""
    output = Path(output)
    output.mkdir(parents=True)
    torch.manual_seed(seed)
    model = model_class(**config["model_config"], dropout=0.)
    prior = float(target.mean())
    with torch.no_grad():
        if 0 < prior < 1:
            model.home_bias.fill_(math.log(prior/(1-prior)))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=0.)
    history, best_bce, best_update, best_state = [], math.inf, 0, None
    started = time.monotonic()
    for update in range(config["max_updates"] + 1):
        if update:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(home, away), target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite memorization loss")
            loss.backward()
            optimizer.step()
        if update % config["evaluate_every"] and update != config["max_updates"]:
            continue
        model.eval()
        with torch.no_grad():
            logits = model(home, away).numpy()
        score = measure(logits, target.numpy(), config)
        history.append(dict(update=update, **score))
        if score["bce"] < best_bce or score["passed"]:
            best_bce, best_update = score["bce"], update
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if score["passed"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(home, away).numpy()
    result = dict(seed=seed, selected_update=best_update, last_update=history[-1]["update"],
        initial=history[0], final=measure(logits, target.numpy(), config),
        elapsed_seconds=time.monotonic()-started, parameter_count=sum(p.numel() for p in model.parameters()),
        checkpoint_criterion="first full pass, otherwise lowest observed training BCE",
        optimizer="Adam; full selected batch; L2=0; dropout=0", dev_used=False, test_used=False)
    torch.save(dict(model_config=model.config, state_dict=best_state, seed=seed, settings=config,
                    selected_update=best_update), output / "best.pt")
    np.savez_compressed(output / "predictions.npz", target=target.numpy(), logit=logits,
                        expected_outcome=np.exp(-np.logaddexp(0., -logits)))
    write_json(output / "metrics.json", result)
    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"seed={seed} passed={result['final']['passed']} update={best_update} "
          f"accuracy={result['final']['decisive_accuracy']} BCE={result['final']['bce']:.6f} "
          f"excess={result['final']['bce_excess']:.6f} "
          f"max_error={result['final']['max_probability_error']:.5f}", flush=True)
    return result


def report(output, config, selection, runs):
    initial = runs[0]["initial"]
    summary = dict(settings=config, sample_selection=selection, runs=runs,
                   passed=all(run["final"]["passed"] for run in runs), dev_used=False, test_used=False)
    write_json(output / "summary.json", summary)
    lines = ["# MLP memorization diagnostic", "",
        f"Result: **{'PASS' if summary['passed'] else 'FAIL'}** across {len(runs)} initializations.", "",
        f"Uses {config['sample_size']} distinct matchups drawn only from the saved seed-{config['data_seed']} "
        f"training partition (sample seed {config['sample_seed']}). "
        "Repeated inputs, including reversed matchups and within-team player permutations, are deduplicated "
        "using actual normalized feature vectors. Identical home/away input multisets are skipped. "
        "Selection does not inspect outcomes, duration, or garbage-time flags. "
        "The full experiment data and splits are unchanged.", "",
        f"Selected targets: {initial['wins']} wins, {initial['ties']} ties, {initial['losses']} losses. "
        f"The theoretical BCE infimum is **{initial['theoretical_bce_infimum']:.6f}**, "
        "equal to the tie fraction × log(2). Binary losses approach zero; each tied target has minimum BCE log(2).", "",
        "Same 44,962-parameter no-context MLP and saved 507-feature preprocessing. "
        f"Dropout=0, L2=0, full-batch Adam learning rate={config['learning_rate']:g}, "
        f"up to {config['max_updates']} updates. No dev or test partition is read.", "",
        "A pass requires 100% decisive accuracy, "
        f"maximum |prediction−target| ≤{config['max_probability_error']:g}, and "
        f"BCE excess over the theoretical infimum ≤{config['max_bce_excess']:g}.", "",
        "| Initialization seed | Update | Decisive accuracy | BCE | BCE excess | Max probability error | Pass |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for run in runs:
        final = run["final"]
        accuracy = final["decisive_accuracy"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {run['seed']} | {run['selected_update']} | {accuracy_text} | {final['bce']:.6f} | "
                     f"{final['bce_excess']:.6f} | {final['max_probability_error']:.6f} | {final['passed']} |")
    lines.extend(["", "A pass establishes that this architecture and optimizer can memorize these examples. "
        "It does not establish held-out performance or rule out other limitations in the full dataset.", "",
        "Artifacts include selected source row IDs/inputs, preprocessing/input hashes, per-initialization "
        "checkpoints, initial/final metrics, optimization histories, and predictions.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summary


def run_diagnostic(data_dir, output, config):
    validate_config(config)
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep diagnostic output and prepared data separate")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh memorization output directory")
    directory = data_dir / f"seed_{config['data_seed']}"
    profiles, manifest, state = load_profiles(directory)
    train = load_partition(directory, "train", len(profiles))
    subset, selection = select_examples(profiles, train, config["sample_size"], config["sample_seed"])
    hashes = {name: digest(directory / name) for name in
              ("profiles.npy", "feature_manifest.json", "preprocessing.json", "train.npz")}
    selection.update(source_partition="train", data_seed=config["data_seed"], sample_seed=config["sample_seed"],
        source_row_indices=subset["row_indices"].tolist(), input_sha256=hashes,
        dev_used=False, test_used=False, duration_filter=False, garbage_time_filter=False, outcome_filter=False)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "selection.json", selection)
    write_json(output / "preprocessing.json", state)
    np.savez_compressed(output / "sample.npz", **subset)
    home = torch.from_numpy(np.ascontiguousarray(profiles[subset["home_indices"]]))
    away = torch.from_numpy(np.ascontiguousarray(profiles[subset["away_indices"]]))
    target = torch.from_numpy(subset["target"])
    torch.set_num_threads(min(config["threads"], os.cpu_count() or 1))
    runs = [fit_subset(home, away, target, config, seed, output / f"seed_{seed}")
            for seed in config["initialization_seeds"]]
    return report(output, config, selection, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/memorization")
    parser.add_argument("--config", type=Path, default=ROOT / "memorization_config.json")
    args = parser.parse_args()
    result = run_diagnostic(args.data_dir, args.output_dir, read_json(args.config))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
