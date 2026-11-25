"""Try balanced batches around 1024 against the existing PMA batch-256 fits.

Keep architecture, seeds, prepared data, LR, L2, and dropout fixed. Four new
passes yield 332 updates versus 329 per old pass; checkpoint selection every
four passes preserves approximately the old selection/update budget. Separate
processes isolate each seed's RNG while training the three independent fits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import math
import multiprocessing
from pathlib import Path
import statistics

import numpy as np
import torch

from .attention import aggregate, comparison_row
from .attention_network import StintAttention
from .train import ROOT, digest, evaluate_test, read_json, run, validate_config, write_json


def train_config(settings, seed):
    keys = ("model_config", "dropout", "l2", "epochs", "batch_size", "balanced_batches",
            "selection_interval", "learning_rate", "patience", "min_delta", "threads", "device")
    config = {key: settings[key] for key in keys}
    config["seed"] = seed
    validate_config(config)
    return config


def validate_settings(settings):
    if not settings["seeds"] or len(settings["seeds"]) != len(set(settings["seeds"])):
        raise ValueError("Require distinct split seeds")
    if isinstance(settings.get("workers", 1), bool) or not isinstance(settings.get("workers", 1), int) or settings.get("workers", 1) < 1:
        raise ValueError("workers must be a positive integer")
    if (settings["batch_size"] != 1024 or settings["balanced_batches"] is not True
            or settings["selection_interval"] != 4 or settings["epochs"] != 400):
        raise ValueError("Require balanced batch1024, selection interval4, and max400 passes")
    for seed in settings["seeds"]:
        train_config(settings, seed)
    model = StintAttention(**settings["model_config"], dropout=settings["dropout"])
    if sum(p.numel() for p in model.parameters()) != 95298 or model.config["pooling"] != "pma":
        raise ValueError("Require the existing four-query, 95,298-parameter PMA model")


def train_one(data_dir, output, settings, seed, resume=False):
    destination = Path(output) / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    # Keep a live log per worker without interleaving independent epoch output.
    with (destination / "train.log").open("a") as stream, redirect_stdout(stream), redirect_stderr(stream):
        measured = run(Path(data_dir) / f"seed_{seed}", destination, train_config(settings, seed),
                       resume=True, model_class=StintAttention)
    return dict(seed=seed, **measured)


def freeze_models(output, settings, records):
    if len(records) != len(settings["seeds"]) or {r["seed"] for r in records} != set(settings["seeds"]):
        raise ValueError("All three trained seeds must finish before test evaluation")
    frozen = dict(settings=settings, test_evaluated_at_freeze=False,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256={str(seed): digest(Path(output) / f"seed_{seed}" / "best.pt") for seed in settings["seeds"]},
        dev_results={str(r["seed"]): r["dev"]["model"]["bce"] for r in records})
    path = Path(output) / "frozen_models.json"
    if path.exists():
        saved = read_json(path)
        if any(saved[key] != frozen[key] for key in ("settings", "checkpoint_sha256", "dev_results")):
            raise ValueError("Frozen PMA batch experiment changed")
        return saved
    write_json(path, frozen)
    return frozen


def read_history(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def jitter_comparison(old_history, new_history, old_steps_per_epoch):
    """Compare loss changes on a shared update grid, using linear interpolation.

    The first two old epochs are excluded to reduce initial-convergence effects.
    This is a descriptive roughness measure, not a generalization statistic.
    """
    old_steps = np.array([int(r.get("optimizer_steps", int(r["epoch"])*old_steps_per_epoch)) for r in old_history])
    new_steps = np.array([int(r["optimizer_steps"]) for r in new_history])
    end = min(old_steps[-1], new_steps[-1])
    grid = np.arange(2*old_steps_per_epoch, end+1, old_steps_per_epoch)
    result = dict(common_update_window_start=int(grid[0]) if len(grid) else None,
                  common_update_window_end=int(grid[-1]) if len(grid) else None,
                  interval_updates=old_steps_per_epoch, observations=len(grid),
                  method="linear interpolation on common optimizer-update grid; first two old epochs excluded")
    for split in ("train", "dev"):
        for name, rows, steps in (("batch256", old_history, old_steps), ("batch1024", new_history, new_steps)):
            values = np.array([float(r[f"{split}_bce"]) for r in rows])
            changes = np.diff(np.interp(grid, steps, values)) if len(grid)>1 else np.array([])
            result[f"{name}_{split}_change_rms"] = float(np.sqrt(np.mean(changes**2))) if len(changes) else None
            result[f"{name}_{split}_change_std"] = float(changes.std(ddof=1)) if len(changes)>1 else None
            result[f"{name}_{split}_maximum_absolute_change"] = float(np.abs(changes).max()) if len(changes) else None
    return result


def write_report(data_dir, output, settings, records, tests, reference_dir):
    old_fits, old_tests, paired, jitter = [], [], [], []
    for record in records:
        seed = record["seed"]
        old_dir = Path(reference_dir) / f"seed_{seed}"
        old_config = read_json(old_dir / "config.json")
        new_config = read_json(output / f"seed_{seed}" / "config.json")
        old_fit = read_json(old_dir / "metrics.json")
        old_test = read_json(old_dir / "test_metrics.json")
        new_test = next(t["metrics"] for t in tests if t["seed"] == seed)
        fixed = ("model_config", "dropout", "l2", "learning_rate", "patience", "min_delta", "threads", "device", "seed")
        if any(old_config["training"][key] != new_config["training"][key] for key in fixed):
            raise ValueError("Batch comparison changed fixed model/optimizer controls")
        if old_test["input_sha256"] != new_test["input_sha256"] or old_config["input_sha256"] != new_config["input_sha256"]:
            raise ValueError("Batch comparison data or saved partitions differ")
        old_fits.append(old_fit)
        old_tests.append(old_test)
        difference = dict(seed=seed)
        for split in ("train", "dev", "test"):
            a = new_test["model"] if split == "test" else record[split]["model"]
            b = old_test["model"] if split == "test" else old_fit[split]["model"]
            difference[f"{split}_bce_difference"] = a["bce"]-b["bce"]
            difference[f"{split}_accuracy_difference"] = a["decisive_accuracy"]-b["decisive_accuracy"]
        paired.append(difference)
        train_count = record["train"]["model"]["examples"]
        old_steps = math.ceil(train_count / old_config["training"]["batch_size"])
        old_history = read_history(old_dir / "history.csv")
        new_history = read_history(output / f"seed_{seed}" / "history.csv")
        jitter.append(dict(seed=seed, **jitter_comparison(old_history, new_history, old_steps)))
    comparison = [comparison_row("PMA batch 256", 95298,
        [r["train"]["model"] for r in old_fits], [r["dev"]["model"] for r in old_fits], [r["model"] for r in old_tests]),
        comparison_row("PMA balanced batch 1024", 95298,
        [r["train"]["model"] for r in records], [r["dev"]["model"] for r in records],
        [r["metrics"]["model"] for r in tests])]
    summary = dict(settings=settings, comparison=comparison, paired_1024_minus_256=paired,
        optimizer_step_jitter=jitter, runs=[dict(seed=r["seed"], best_epoch=r["best_epoch"], last_epoch=r["last_epoch"],
            best_optimizer_steps=r["best_optimizer_steps"], final_optimizer_steps=r["final_optimizer_steps"],
            train=r["train"]["model"], dev=r["dev"]["model"],
            test=next(t["metrics"]["model"] for t in tests if t["seed"] == r["seed"])) for r in records])
    write_json(output / "summary.json", summary)
    for name, rows in (("comparison.csv", comparison), ("paired_differences.csv", paired), ("jitter.csv", jitter)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# PMA batch-size diagnostic: 256 versus balanced 1024", "",
        "Three new fits reuse the existing PMA architecture, saved split/initialization seeds 42/43/44, "
        "all stints, exact player features and preprocessing, soft targets, LR=0.001, L2=0.001, and dropout=0. "
        "Only the batch regime and corresponding training/evaluation budgets change.", "",
        "Old batches: 329 updates per pass (328×256 plus a final batch of 92). "
        "New batches: 83 balanced updates per pass, with 1,012/1,013 stints per batch; every row is retained. "
        "The size change and removal of the small final batch are a combined intervention.", "",
        "The new budget is 400 passes (33,200 updates), versus 100 old passes (32,900). "
        "Checkpoints and early stopping are eligible every four new passes (332 updates), versus every old pass (329). "
        "Patience remains 12 eligible checks (3,984 versus 3,948 updates); min_delta remains 0.0001. "
        "Both full-partition losses are logged each pass, but off-cadence points cannot select a checkpoint. "
        "All three dev-selected checkpoints are frozen before test evaluation.", "",
        "## Matched results", "",
        "Means ± sample standard deviations across three seeds; accuracy excludes ties and BCE includes them.", "",
        "| Batch regime | Dev BCE | Test BCE | Test decisive accuracy |",
        "|---|---:|---:|---:|"]
    for row in comparison:
        lines.append(f"| {row['model']} | {row['dev_bce_mean']:.6f} ± {row['dev_bce_std']:.6f} | "
            f"{row['test_bce_mean']:.6f} ± {row['test_bce_std']:.6f} | "
            f"{row['test_decisive_accuracy_mean']:.2%} ± {100*row['test_decisive_accuracy_std']:.2f} pp |")
    lines.extend(["", "## Per-seed selected checkpoints", "",
        "| Seed | Best pass | Best update | Last pass | Train BCE | Dev BCE | Test BCE | Test accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in summary["runs"]:
        lines.append(f"| {row['seed']} | {row['best_epoch']} | {row['best_optimizer_steps']} | {row['last_epoch']} | "
            f"{row['train']['bce']:.6f} | {row['dev']['bce']:.6f} | {row['test']['bce']:.6f} | "
            f"{row['test']['decisive_accuracy']:.2%} |")
    lines.extend(["", "## Loss fluctuations at matched optimizer-step intervals", "",
        "RMS changes use linearly interpolated losses every 329 updates over the common trained window, "
        "excluding the initial two old epochs. This separates per-pass visual smoothing from a descriptive "
        "comparison at approximately equal update intervals; it does not establish better prediction.", "",
        "| Seed | Train RMS change: 256 | Train RMS change: 1024 | Dev RMS change: 256 | Dev RMS change: 1024 |",
        "|---|---:|---:|---:|---:|"])
    for row in jitter:
        values = [row[f"{batch}_{split}_change_rms"] for split in ("train", "dev") for batch in ("batch256", "batch1024")]
        lines.append(f"| {row['seed']} | " + " | ".join(f"{v:.6f}" if v is not None else "N/A" for v in values) + " |")
    lines.extend(["", "Histories additionally log BCE, the matrix L2 penalty and regularized objective, "
        "logit mean/std, mean prediction, checkpoint eligibility, and cumulative optimizer updates. "
        "Three process-isolated workers use four Torch threads each; paired seeds have identical initialization "
        "and permutation streams, with different batch boundaries. Existing test sets have already been reported, "
        "so this is a matched diagnostic comparison rather than a fresh independent holdout.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summary


def run_experiment(data_dir, output, settings, *, resume=False, reference_dir=ROOT / "outputs/attention_pooling/pma"):
    validate_settings(settings)
    torch.set_num_threads(settings["threads"])
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep batch experiment output separate from data")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Use fresh batch experiment output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != settings:
        raise ValueError("Existing batch experiment settings differ")
    write_json(config_path, settings)
    records = []
    if settings.get("workers", 1) == 1:
        for seed in settings["seeds"]:
            records.append(train_one(data_dir, output, settings, seed, resume))
            write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(settings["seeds"]), test_evaluated=False))
    else:
        with ProcessPoolExecutor(max_workers=min(settings["workers"], len(settings["seeds"])),
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(train_one, data_dir, output, settings, seed, resume): seed for seed in settings["seeds"]}
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                print(f"Completed seed={record['seed']} best_pass={record['best_epoch']} "
                      f"best_update={record['best_optimizer_steps']} dev_BCE={record['dev']['model']['bce']:.6f}", flush=True)
                write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(settings["seeds"]), test_evaluated=False))
    records.sort(key=lambda r: settings["seeds"].index(r["seed"]))
    frozen = freeze_models(output, settings, records)
    tests = []
    for seed in settings["seeds"]:
        destination = output / f"seed_{seed}"
        if digest(destination / "best.pt") != frozen["checkpoint_sha256"][str(seed)]:
            raise ValueError("Checkpoint changed after freezing")
        measured = evaluate_test(data_dir / f"seed_{seed}", destination, model_class=StintAttention)
        tests.append(dict(seed=seed, metrics=measured))
    summary = write_report(data_dir, output, settings, records, tests, reference_dir)
    write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(records), test_evaluated=True))
    for row in summary["comparison"]:
        print(f"{row['model']}: test BCE={row['test_bce_mean']:.6f}, accuracy={row['test_decisive_accuracy_mean']:.2%}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/pma_batch_1024")
    parser.add_argument("--config", type=Path, default=ROOT / "pma_batch_config.json")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs/attention_pooling/pma")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.output_dir, read_json(args.config), resume=args.resume, reference_dir=args.reference_dir)


if __name__ == "__main__":
    main()
