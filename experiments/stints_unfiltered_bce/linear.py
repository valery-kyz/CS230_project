"""Fit a 508-parameter soft-label logistic baseline on the saved MLP splits.

The input is mean(home player features) minus mean(away player features).
Fit train-only mean BCE + 0.5 * L2 * squared weight norm in float64. All three
models are frozen before evaluating test. No context, filtering, or dropout.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from .linear_model import StintLinear
from .train import (ROOT, digest, ensure_disjoint, load_partition, load_profiles,
                    metrics, provenance, read_json, write_json)


def validate_config(config):
    for key in ("max_iterations", "history_size", "pool_batch_size", "threads"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("l2", "gradient_tolerance", "change_tolerance"):
        if isinstance(config[key], bool) or not np.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    seeds = config["seeds"]
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)):
        raise ValueError("Require distinct nonnegative integer seeds")


def pooled_difference(profiles, partition, batch_size=1024):
    """Pool in chunks without duplicating every player feature row in memory."""
    if batch_size < 1:
        raise ValueError("Pooling batch size must be positive")
    count = len(partition["target"])
    result = np.empty((count, profiles.shape[1]), dtype=np.float64)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        home = profiles[partition["home_indices"][start:stop]].mean(axis=1, dtype=np.float64)
        away = profiles[partition["away_indices"][start:stop]].mean(axis=1, dtype=np.float64)
        result[start:stop] = home - away
    return torch.from_numpy(result)


def objective(model, difference, target, l2):
    bce = F.binary_cross_entropy_with_logits(model.logits_from_difference(difference), target)
    return bce + .5 * l2 * model.weight.square().sum(), bce


def fit(model, difference, target, config):
    """Solve the fixed convex objective; closure calls are function evaluations."""
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=config["max_iterations"],
        tolerance_grad=config["gradient_tolerance"], tolerance_change=config["change_tolerance"],
        history_size=config["history_size"], line_search_fn="strong_wolfe")
    evaluations = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        total, bce = objective(model, difference, target, config["l2"])
        if not torch.isfinite(total):
            raise ValueError("Nonfinite linear training objective")
        total.backward()
        gradient = max(float(p.grad.detach().abs().max()) for p in model.parameters())
        evaluations.append(dict(function_evaluation=len(evaluations), train_bce=float(bce.detach()),
                                objective=float(total.detach()), gradient_inf=gradient))
        return total

    optimizer.step(closure)
    # LBFGS.step returns its initial loss; explicitly measure the final solution.
    optimizer.zero_grad(set_to_none=True)
    total, bce = objective(model, difference, target, config["l2"])
    total.backward()
    gradient = max(float(p.grad.detach().abs().max()) for p in model.parameters())
    if not math.isfinite(gradient):
        raise ValueError("Nonfinite final linear gradient")
    state = optimizer.state[model.weight]
    return evaluations, dict(iterations=int(state.get("n_iter", 0)),
        function_evaluations=len(evaluations), final_objective=float(total.detach()),
        final_train_bce=float(bce.detach()), final_gradient_inf=gradient,
        gradient_tolerance_met=gradient <= config["gradient_tolerance"],
        precision="float64", optimizer="full-batch LBFGS, strong_wolfe")


@torch.no_grad()
def predictions(model, profiles, partition, batch_size):
    return model.logits_from_difference(pooled_difference(profiles, partition, batch_size)).numpy()


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_seed(directory, output, seed, config, *, resume=False):
    directory, output = Path(directory), Path(output)
    hashes = provenance(directory)
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError(f"Choose a fresh output directory or --resume: {output}")
        saved_config = read_json(output / "config.json")
        if saved_config["settings"] != config or saved_config["seed"] != seed or saved_config["input_sha256"] != hashes:
            raise ValueError("Existing linear run settings or input hashes differ")
        if (output / "metrics.json").exists():
            return read_json(output / "metrics.json")
    started = time.monotonic()
    profiles, manifest, preprocessing = load_profiles(directory)
    train = load_partition(directory, "train", len(profiles))
    dev = load_partition(directory, "dev", len(profiles))
    ensure_disjoint(train, dev)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", dict(settings=config, seed=seed, input_sha256=hashes,
        parameter_count=508, model="linear_logistic", context_features=[], test_used_for_fitting=False,
        feature_representation="mean(home) - mean(away)",
        objective="mean soft-label BCE + 0.5*l2*sum(weight**2); bias unpenalized"))
    model = StintLinear(profiles.shape[1]).double()
    prior = float(train["target"].astype(np.float64).mean())
    if not 0 < prior < 1:
        raise ValueError("Require training mean target strictly between 0 and 1")
    with torch.no_grad():
        model.home_bias.fill_(math.log(prior/(1-prior)))
    difference = pooled_difference(profiles, train, config["pool_batch_size"])
    target = torch.from_numpy(train["target"].astype(np.float64))
    history, optimization = fit(model, difference, target, config)
    checkpoint = dict(model_config=model.config, state_dict=model.state_dict(), train_prior=prior,
        settings=config, seed=seed, feature_names=manifest["feature_names"], preprocessing=preprocessing,
        input_sha256=hashes, optimization=optimization)
    torch.save(checkpoint, output / "best.pt.tmp")
    (output / "best.pt.tmp").replace(output / "best.pt")
    result = dict(seed=seed, parameter_count=508, optimization=optimization, test_evaluated=False)
    for name, partition in (("train", train), ("dev", dev)):
        logits = predictions(model, profiles, partition, config["pool_batch_size"])
        result[name] = dict(model=metrics(logits, partition["target"]),
            constant_baseline=metrics(np.full(len(logits), math.log(prior/(1-prior))), partition["target"]))
    write_csv(output / "history.csv", history)
    write_csv(output / "coefficients.csv", [dict(feature=name, coefficient=float(weight))
        for name, weight in zip(manifest["feature_names"], model.weight.detach().numpy())])
    result["elapsed_seconds"] = time.monotonic() - started
    write_json(output / "metrics.json", result)
    print(f"seed={seed} train_bce={result['train']['model']['bce']:.6f} "
          f"dev_bce={result['dev']['model']['bce']:.6f} "
          f"dev_accuracy={result['dev']['model']['decisive_accuracy']:.2%} "
          f"iterations={optimization['iterations']} gradient_inf={optimization['final_gradient_inf']:.3g}", flush=True)
    return result


def evaluate(directory, output, config):
    saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    profiles, manifest, state = load_profiles(directory)
    if (provenance(directory) != saved["input_sha256"] or state != saved["preprocessing"]
            or manifest["feature_names"] != saved["feature_names"]):
        raise ValueError("Linear checkpoint and evaluation inputs differ")
    train, dev, test = [load_partition(directory, name, len(profiles)) for name in ("train", "dev", "test")]
    ensure_disjoint(train, dev, test)
    model = StintLinear(**saved["model_config"]).double()
    model.load_state_dict(saved["state_dict"])
    logits = predictions(model, profiles, test, config["pool_batch_size"])
    prior = saved["train_prior"]
    result = dict(seed=saved["seed"], input_sha256=provenance(directory, include_test=True),
        model=metrics(logits, test["target"]),
        constant_baseline=metrics(np.full(len(logits), math.log(prior/(1-prior))), test["target"]))
    write_json(output / "test_metrics.json", result)
    np.savez_compressed(output / "test_predictions.npz", row_indices=test["row_indices"], target=test["target"],
        logit=logits, expected_outcome=np.exp(-np.logaddexp(0., -logits)))
    return result


def aggregate(scores):
    result = {}
    for name in ("bce", "decisive_accuracy"):
        values = [s[name] for s in scores]
        result[name + "_mean"] = statistics.mean(values) if all(v is not None for v in values) else None
        result[name + "_std"] = statistics.stdev(values) if len(values)>1 and all(v is not None for v in values) else 0.
    return result


def report(output, config, fits, tests, mlp_output_dir):
    comparison = []
    comparison.append(dict(model="Constant baseline", parameters=1,
        **aggregate([r["constant_baseline"] for r in tests])))
    comparison.append(dict(model="Linear logistic", parameters=508,
        **aggregate([r["model"] for r in tests])))
    if mlp_output_dir is not None and (Path(mlp_output_dir) / "test_summary.json").exists():
        mlp_output_dir = Path(mlp_output_dir)
        mlp = read_json(mlp_output_dir / "test_summary.json")
        if {r["seed"] for r in mlp["results"]} != set(config["seeds"]):
            raise ValueError("MLP comparison seeds differ from linear seeds")
        for test in tests:
            previous = next(r["metrics"] for r in mlp["results"] if r["seed"] == test["seed"])
            if test["input_sha256"] != previous["input_sha256"]:
                raise ValueError("MLP comparison does not use identical prepared data/test splits")
        comparison.append(dict(model="Selected MLP", parameters=44962,
            **aggregate([r["metrics"]["model"] for r in mlp["results"]])))
    summary = dict(settings=config, results=tests, comparison=comparison,
        train=aggregate([r["train"]["model"] for r in fits]),
        dev=aggregate([r["dev"]["model"] for r in fits]),
        test=aggregate([r["model"] for r in tests]))
    write_json(output / "summary.json", summary)
    lines = ["# Linear stint baseline", "",
        "Soft-label logistic regression: `logit = w · (mean(home features) - mean(away features)) + home_bias`. "
        "There are 507 coefficients and one bias (508 parameters), with no hidden layers or context.", "",
        "Uses all 120,086 stints, the exact 507 player features, saved training-only 3/97 clipping/normalization, "
        "and the same random 70/15/15 splits (seeds 42/43/44) as the MLP. "
        "Targets are win=1, tie=0.5, loss=0; all stints contribute equally to BCE. "
        "Accuracy includes decisive stints only.", "",
        f"Fixed L2={config['l2']:g} on feature coefficients; the home bias is unpenalized. "
        "Full-batch float64 LBFGS minimizes `mean(BCE) + 0.5*L2*sum(w²)`. "
        "No baseline hyperparameter search or dev-based checkpoint selection is performed. "
        "All three fitted models are frozen before test evaluation.", "",
        "## Test comparison", "",
        "Means ± sample standard deviations across the three saved splits.", "",
        "| Model | Parameters | Test BCE | Decisive accuracy |",
        "|---|---:|---:|---:|"]
    for row in comparison:
        accuracy = (f"{row['decisive_accuracy_mean']:.2%} ± {100*row['decisive_accuracy_std']:.2f} pp"
                    if row["decisive_accuracy_mean"] is not None else "N/A")
        lines.append(f"| {row['model']} | {row['parameters']:,} | {row['bce_mean']:.6f} ± "
                     f"{row['bce_std']:.6f} | {accuracy} |")
    lines.extend(["", "## Per-seed linear results", "",
        "| Seed | Train BCE | Dev BCE | Test BCE | Test accuracy | Final gradient ∞ norm |",
        "|---|---:|---:|---:|---:|---:|"])
    for fit_result, test in zip(fits, tests):
        accuracy = test["model"]["decisive_accuracy"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {test['seed']} | {fit_result['train']['model']['bce']:.6f} | "
            f"{fit_result['dev']['model']['bce']:.6f} | {test['model']['bce']:.6f} | {accuracy_text} | "
            f"{fit_result['optimization']['final_gradient_inf']:.3g} |")
    lines.extend(["", "Closure history rows are function evaluations (including line-search trials), not epochs. "
        "`metrics.json` records optimizer iterations, final objective, and the full-gradient convergence check.", "",
        "The sigmoid output is an expected outcome score P(home win)+0.5×P(tie), not a separate tie probability. "
        "These are retrospective same-season-profile, random-stint-split results. "
        "The test partitions were already used to report the MLP; this is a matched diagnostic comparison.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summary


def run_baseline(data_dir, output, config, *, resume=False, mlp_output_dir=ROOT / "outputs"):
    validate_config(config)
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep linear output separate from prepared data")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Choose fresh linear output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(config["threads"], os.cpu_count() or 1))
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Existing linear baseline settings differ")
    write_json(config_path, config)
    fits = [train_seed(data_dir / f"seed_{seed}", output / f"seed_{seed}", seed, config, resume=resume)
            for seed in config["seeds"]]
    frozen = dict(settings=config, test_evaluated_at_freeze=False,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256={str(seed): digest(output / f"seed_{seed}" / "best.pt") for seed in config["seeds"]})
    frozen_path = output / "frozen_models.json"
    if frozen_path.exists():
        existing = read_json(frozen_path)
        if any(existing[key] != frozen[key] for key in ("settings", "checkpoint_sha256")):
            raise ValueError("Frozen baseline models changed")
    else:
        write_json(frozen_path, frozen)
    tests = [evaluate(data_dir / f"seed_{seed}", output / f"seed_{seed}", config) for seed in config["seeds"]]
    summary = report(output, config, fits, tests, mlp_output_dir)
    print(f"Mean linear test BCE={summary['test']['bce_mean']:.6f}; "
          f"decisive accuracy={summary['test']['decisive_accuracy_mean']:.2%}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/linear_baseline")
    parser.add_argument("--config", type=Path, default=ROOT / "linear_config.json")
    parser.add_argument("--mlp-output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_baseline(args.data_dir, args.output_dir, read_json(args.config), resume=args.resume,
                 mlp_output_dir=args.mlp_output_dir)


if __name__ == "__main__":
    main()
