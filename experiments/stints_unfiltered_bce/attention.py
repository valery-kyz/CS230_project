"""Compare fixed no-context attention models with mean pooling or four-query PMA.

The six models use identical prepared data and training settings. All six
dev-selected checkpoints are frozen before either variant is evaluated on test.
Existing MLP/linear outputs are read only for a matched diagnostic comparison.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import statistics

import numpy as np
import torch

from .attention_network import StintAttention
from .memorization import fit_subset, select_examples
from .train import (ROOT, digest, ensure_disjoint, evaluate_test, load_partition, load_profiles,
                    read_json, run, tensor_partition, validate_config, write_json)

EXPECTED_PARAMETERS = {"mean": 62050, "pma": 95298}


def training_config(settings, variant, seed):
    if variant not in EXPECTED_PARAMETERS:
        raise ValueError("Unknown attention pooling variant")
    config = {key: settings[key] for key in ("epochs", "batch_size", "learning_rate", "patience",
                                            "min_delta", "threads", "device", "dropout", "l2")}
    config.update(seed=seed, model_config=dict(settings["model_config"], pooling=variant))
    validate_config(config)
    return config


def validate_settings(settings):
    if set(settings["variants"]) != set(EXPECTED_PARAMETERS) or len(settings["variants"]) != 2:
        raise ValueError("Require exactly the mean and PMA variants")
    if not settings["seeds"] or len(settings["seeds"]) != len(set(settings["seeds"])):
        raise ValueError("Require distinct split seeds")
    for variant in settings["variants"]:
        for seed in settings["seeds"]:
            config = training_config(settings, variant, seed)
            model = StintAttention(**config["model_config"], dropout=config["dropout"])
            if sum(p.numel() for p in model.parameters()) != EXPECTED_PARAMETERS[variant]:
                raise ValueError("Architecture differs from the agreed widths/query count")


def invariant_checks(model, home, away):
    model.eval()
    with torch.no_grad():
        logits = model(home, away)
        permuted = model(home[:, [4, 1, 3, 0, 2]], away[:, [2, 4, 0, 3, 1]])
        reversed_logits = model(away, home, venue_sign=-1.)
    permutation_error = float((logits-permuted).abs().max())
    swap_error = float((logits+reversed_logits).abs().max())
    if permutation_error > 1e-5 or swap_error > 1e-5:
        raise ValueError("Attention model failed permutation or team/venue reversal invariance")
    return dict(permutation_logit_error=permutation_error, team_venue_swap_logit_error=swap_error)


def run_capacity_checks(data_dir, output, settings, *, resume=False):
    directory = Path(data_dir) / f"seed_{settings['memorization']['data_seed']}"
    profiles, _, _ = load_profiles(directory)
    train = load_partition(directory, "train", len(profiles))
    subset, selection = select_examples(profiles, train, settings["memorization"]["sample_size"],
                                        settings["memorization"]["sample_seed"])
    selection.update(source_row_indices=subset["row_indices"].tolist(),
        input_sha256={name: digest(directory / name) for name in
                      ("profiles.npy", "train.npz", "preprocessing.json", "feature_manifest.json")},
        source_partition="train", dev_used=False, test_used=False)
    capacity = Path(output) / "memorization"
    capacity.mkdir(exist_ok=True)
    selection_path = capacity / "selection.json"
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError("Existing attention capacity-check sample or inputs differ")
    write_json(selection_path, selection)
    np.savez_compressed(capacity / "sample.npz", **subset)
    home = torch.from_numpy(np.ascontiguousarray(profiles[subset["home_indices"]]))
    away = torch.from_numpy(np.ascontiguousarray(profiles[subset["away_indices"]]))
    target = torch.from_numpy(subset["target"])
    results = []
    torch.set_num_threads(settings["threads"])
    for variant in settings["variants"]:
        config = dict(settings["memorization"], initialization_seeds=settings["seeds"],
            learning_rate=settings["learning_rate"], dropout=0., l2=0., threads=settings["threads"],
            model_config=dict(settings["model_config"], pooling=variant))
        for seed in settings["seeds"]:
            destination = capacity / variant / f"seed_{seed}"
            if (destination / "metrics.json").exists() and resume:
                checkpoint = torch.load(destination / "best.pt", weights_only=True, map_location="cpu")
                if checkpoint["settings"] != config or checkpoint["seed"] != seed:
                    raise ValueError("Completed attention capacity check has different settings")
                measured = read_json(destination / "metrics.json")
            else:
                if destination.exists():
                    if not resume:
                        raise ValueError("Use fresh capacity-check output or --resume")
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                    destination.rename(destination.with_name(destination.name + ".incomplete_" + stamp))
                measured = fit_subset(home, away, target, config, seed, destination, model_class=StintAttention)
                checkpoint = torch.load(destination / "best.pt", weights_only=True, map_location="cpu")
            model = StintAttention(**checkpoint["model_config"])
            model.load_state_dict(checkpoint["state_dict"])
            checked = invariant_checks(model, home[:8], away[:8])
            results.append(dict(variant=variant, seed=seed, metrics=measured, invariance=checked))
            if not measured["final"]["passed"]:
                write_json(capacity / "summary.json", dict(passed=False, results=results))
                raise RuntimeError(f"{variant} seed {seed} failed the memorization diagnostic")
    write_json(capacity / "summary.json", dict(passed=True, results=results))
    return results


def freeze_models(output, settings, records):
    expected = {(variant, seed) for variant in settings["variants"] for seed in settings["seeds"]}
    if len(records) != len(expected) or {(r["variant"], r["seed"]) for r in records} != expected:
        raise ValueError("Every variant/seed run must finish before freezing checkpoints")
    frozen = dict(settings=settings, test_evaluated_at_freeze=False,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256={f"{variant}/seed_{seed}": digest(Path(output) / variant / f"seed_{seed}" / "best.pt")
                           for variant, seed in sorted(expected)},
        dev_results=[dict(variant=r["variant"], seed=r["seed"], bce=r["dev"]["model"]["bce"])
                     for r in records])
    path = Path(output) / "frozen_models.json"
    if path.exists():
        existing = read_json(path)
        for key in ("settings", "checkpoint_sha256", "dev_results"):
            if existing[key] != frozen[key]:
                raise ValueError("Frozen attention models/settings/dev results changed")
        return existing
    write_json(path, frozen)
    return frozen


def evaluate_all(data_dir, output, settings):
    frozen = read_json(Path(output) / "frozen_models.json")
    if frozen["settings"] != settings:
        raise ValueError("Frozen attention settings differ")
    results = []
    for variant in settings["variants"]:
        for seed in settings["seeds"]:
            run_dir = Path(output) / variant / f"seed_{seed}"
            if digest(run_dir / "best.pt") != frozen["checkpoint_sha256"][f"{variant}/seed_{seed}"]:
                raise ValueError("Attention checkpoint changed after freezing")
            result = evaluate_test(Path(data_dir) / f"seed_{seed}", run_dir, model_class=StintAttention)
            results.append(dict(variant=variant, seed=seed, metrics=result))
    return results


def aggregate(scores):
    result = {}
    for key in ("bce", "decisive_accuracy"):
        values = [score[key] for score in scores]
        result[key + "_mean"] = statistics.mean(values) if all(v is not None for v in values) else None
        result[key + "_std"] = (statistics.stdev(values) if len(values)>1 else 0.) if all(v is not None for v in values) else None
    return result


def comparison_row(name, parameters, train, dev, test):
    row = dict(model=name, parameter_count=parameters)
    for split, scores in (("train", train), ("dev", dev), ("test", test)):
        for key, value in aggregate(scores).items():
            row[f"{split}_{key}"] = value
    return row


def reference_rows(reference_dir, settings, tests):
    """Read existing baselines only after verifying matching test/data hashes."""
    reference_dir = Path(reference_dir)
    rows = []
    by_seed = {r["seed"]: r["metrics"] for r in tests if r["variant"] == settings["variants"][0]}
    mlp_path = reference_dir / "test_summary.json"
    if mlp_path.exists():
        saved = read_json(mlp_path)
        if {r["seed"] for r in saved["results"]} != set(settings["seeds"]):
            raise ValueError("MLP reference uses different seeds")
        fitted, scores = [], []
        for item in saved["results"]:
            if item["metrics"]["input_sha256"] != by_seed[item["seed"]]["input_sha256"]:
                raise ValueError("MLP reference data/splits differ from attention")
            fitted.append(read_json(reference_dir / saved["configuration"] / f"seed_{item['seed']}" / "metrics.json"))
            scores.append(item["metrics"]["model"])
        rows.append(comparison_row("MLP mean pooling", 44962, [r["train"]["model"] for r in fitted],
            [r["dev"]["model"] for r in fitted], scores))
    linear_dir = reference_dir / "linear_baseline"
    linear_path = linear_dir / "summary.json"
    if linear_path.exists():
        saved = read_json(linear_path)
        if {r["seed"] for r in saved["results"]} != set(settings["seeds"]):
            raise ValueError("Linear reference uses different seeds")
        fitted, scores = [], []
        for item in saved["results"]:
            if item["input_sha256"] != by_seed[item["seed"]]["input_sha256"]:
                raise ValueError("Linear reference data/splits differ from attention")
            fitted.append(read_json(linear_dir / f"seed_{item['seed']}" / "metrics.json"))
            scores.append(item["model"])
        rows.append(comparison_row("Linear logistic", 508, [r["train"]["model"] for r in fitted],
            [r["dev"]["model"] for r in fitted], scores))
    return rows


def write_report(output, settings, records, tests, reference_dir):
    comparison = []
    for variant in settings["variants"]:
        fitted = [r for r in records if r["variant"] == variant]
        scores = [r["metrics"]["model"] for r in tests if r["variant"] == variant]
        comparison.append(comparison_row("Attention + " + ("PMA" if variant == "pma" else "mean pooling"),
            EXPECTED_PARAMETERS[variant], [r["train"]["model"] for r in fitted],
            [r["dev"]["model"] for r in fitted], scores))
    comparison.extend(reference_rows(reference_dir, settings, tests))
    first_variant = settings["variants"][0]
    fitted = [r for r in records if r["variant"] == first_variant]
    test_baselines = [r["metrics"]["constant_baseline"] for r in tests if r["variant"] == first_variant]
    comparison.append(comparison_row("Constant baseline", 1, [r["train"]["constant_baseline"] for r in fitted],
        [r["dev"]["constant_baseline"] for r in fitted], test_baselines))
    paired = []
    for seed in settings["seeds"]:
        pair = dict(seed=seed)
        for split in ("train", "dev", "test"):
            lookup = ({r["variant"]: r["metrics"]["model"] for r in tests if r["seed"] == seed}
                      if split == "test" else {r["variant"]: r[split]["model"] for r in records if r["seed"] == seed})
            pair[f"{split}_bce_difference"] = lookup["pma"]["bce"] - lookup["mean"]["bce"]
            pair[f"{split}_accuracy_difference"] = (lookup["pma"]["decisive_accuracy"] - lookup["mean"]["decisive_accuracy"]
                if lookup["pma"]["decisive_accuracy"] is not None and lookup["mean"]["decisive_accuracy"] is not None else None)
        paired.append(pair)
    summary = dict(settings=settings, comparison=comparison, paired_pma_minus_mean=paired,
        runs=[dict(variant=r["variant"], seed=r["seed"], parameter_count=EXPECTED_PARAMETERS[r["variant"]],
            best_epoch=r["best_epoch"], last_epoch=r["last_epoch"], train=r["train"]["model"], dev=r["dev"]["model"],
            test=next(t["metrics"]["model"] for t in tests if t["variant"]==r["variant"] and t["seed"]==r["seed"]))
            for r in records])
    write_json(output / "summary.json", summary)
    for name, rows in (("comparison.csv", comparison), ("paired_differences.csv", paired)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# No-context attention: mean pooling versus PMA", "",
        "Six fixed fits compare two pooling variants across the same saved random splits (42/43/44). "
        "All 120,086 stints, 507 player features, train-only 3/97 clipping/normalization, and "
        "win=1/tie=0.5/loss=0 targets are unchanged. BCE weights stints equally; accuracy excludes ties.", "",
        "Both variants share the 507→64→32 player encoder, one four-head teammate self-attention block, "
        "and one four-head opponent cross-attention block. Blocks use residuals, LayerNorm, and "
        "32→64→32 feed-forward layers. There are no game-context inputs or player positional encodings.", "",
        "Mean pooling produces 32 values per team and a 128→64→32→1 head (62,050 parameters). "
        "PMA uses four shared learned 32-dimensional query vectors, a shared pooling attention block, "
        "and four concatenated summaries per team. Its head is 512→64→32→1 (95,298 parameters). "
        "Both logits subtract reversed-team scorer outputs and add a learned home bias.", "",
        f"Fixed training: Adam LR={settings['learning_rate']:g}, L2={settings['l2']:g}, "
        f"dropout={settings['dropout']:g}, batch={settings['batch_size']}, at most {settings['epochs']} epochs, "
        f"patience={settings['patience']}, min_delta={settings['min_delta']:g}. "
        "L2 applies to matrix parameters including learned PMA queries; biases and LayerNorm vectors are unpenalized. "
        "Checkpoints minimize dev BCE. All six checkpoints are frozen before either predefined variant's test evaluation.", "",
        "## Matched comparison", "",
        "Means ± sample standard deviations across three split/initialization seeds.", "",
        "| Model | Parameters | Dev BCE | Test BCE | Test decisive accuracy |",
        "|---|---:|---:|---:|---:|"]
    for row in comparison:
        accuracy = (f"{row['test_decisive_accuracy_mean']:.2%} ± {100*row['test_decisive_accuracy_std']:.2f} pp"
                    if row["test_decisive_accuracy_mean"] is not None else "N/A")
        lines.append(f"| {row['model']} | {row['parameter_count']:,} | {row['dev_bce_mean']:.6f} ± "
            f"{row['dev_bce_std']:.6f} | {row['test_bce_mean']:.6f} ± {row['test_bce_std']:.6f} | {accuracy} |")
    lines.extend(["", "## Per-seed attention results", "",
        "| Pooling | Seed | Selected epoch | Train BCE | Dev BCE | Test BCE | Test decisive accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for row in summary["runs"]:
        accuracy = row["test"]["decisive_accuracy"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {row['variant']} | {row['seed']} | {row['best_epoch']} | {row['train']['bce']:.6f} | "
            f"{row['dev']['bce']:.6f} | {row['test']['bce']:.6f} | {accuracy_text} |")
    lines.extend(["", "PMA changes both pooling flexibility and the representation/parameter count. "
        "This comparison evaluates that combined design. Four queries still compress the player inputs "
        "and may learn redundant summaries. The existing test sets were already used for earlier reports; "
        "this is a matched diagnostic comparison, not an independent new holdout.", "",
        "The preflight memorization checks, input hashes, checkpoint hashes, histories, learning curves, "
        "test predictions, metrics, and paired PMA-minus-mean differences are saved alongside this report.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summary


def run_experiment(data_dir, output, settings, *, resume=False, reference_dir=ROOT / "outputs"):
    validate_settings(settings)
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep attention output and prepared data separate")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Choose fresh attention output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != settings:
        raise ValueError("Existing attention experiment settings differ")
    write_json(config_path, settings)
    run_capacity_checks(data_dir, output, settings, resume=resume)
    records = []
    for seed in settings["seeds"]:
        directory = data_dir / f"seed_{seed}"
        values, manifest, state = load_profiles(directory)
        train = load_partition(directory, "train", len(values))
        dev = load_partition(directory, "dev", len(values))
        ensure_disjoint(train, dev)
        dataset = (torch.from_numpy(values), manifest, state, train, dev, tensor_partition(train), tensor_partition(dev))
        for variant in settings["variants"]:
            print(f"\nAttention {variant}, split/initialization seed={seed}", flush=True)
            measured = run(directory, output / variant / f"seed_{seed}", training_config(settings, variant, seed),
                           resume=resume, dataset=dataset, model_class=StintAttention)
            records.append(dict(variant=variant, seed=seed, **measured))
            write_json(output / "progress.json", dict(completed_runs=len(records),
                       total_runs=len(settings["variants"])*len(settings["seeds"]), test_evaluated=False))
    freeze_models(output, settings, records)
    tests = evaluate_all(data_dir, output, settings)
    summary = write_report(output, settings, records, tests, reference_dir)
    write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(records), test_evaluated=True))
    for row in summary["comparison"]:
        print(f"{row['model']}: test BCE={row['test_bce_mean']:.6f}, accuracy={row['test_decisive_accuracy_mean']:.2%}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/attention_pooling")
    parser.add_argument("--config", type=Path, default=ROOT / "attention_config.json")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.output_dir, read_json(args.config), resume=args.resume,
                   reference_dir=args.reference_dir)


if __name__ == "__main__":
    main()
