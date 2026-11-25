"""Run the 3x3 dropout/L2 grid on the same three random stint partitions."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .train import (ROOT, digest, ensure_disjoint, evaluate_test, load_partition,
                    load_profiles, read_json, run, tensor_partition, write_json)


def configurations(settings):
    configs = []
    for dropout in settings["dropouts"]:
        for l2 in settings["l2_coefficients"]:
            configs.append(dict(id=f"config_{len(configs)+1:02d}", dropout=dropout, l2=l2))
    if len({(c["dropout"], c["l2"]) for c in configs}) != len(configs):
        raise ValueError("Grid configurations must be distinct")
    if len(set(settings["seeds"])) != len(settings["seeds"]):
        raise ValueError("Split seeds must be distinct")
    return configs


def training_config(settings, grid, seed):
    config = {key: settings[key] for key in ("model_config", "epochs", "batch_size", "learning_rate",
                                            "patience", "min_delta", "threads", "device")}
    return dict(config, seed=seed, dropout=grid["dropout"], l2=grid["l2"])


def summarize(records, grids, seeds):
    results = []
    for grid in grids:
        matches = [r for r in records if r["configuration"] == grid["id"]]
        if {r["seed"] for r in matches} != set(seeds) or len(matches) != len(seeds):
            raise ValueError(f"Missing or repeated seed results for {grid['id']}")
        values = [r["dev_bce"] for r in matches]
        accuracy = [r["dev_decisive_accuracy"] for r in matches]
        results.append(dict(configuration=grid["id"], dropout=grid["dropout"], l2=grid["l2"],
            runs=len(matches), dev_bce_mean=statistics.mean(values),
            dev_bce_std=statistics.stdev(values) if len(values) > 1 else 0.,
            dev_decisive_accuracy_mean=statistics.mean(accuracy) if all(v is not None for v in accuracy) else None,
            train_bce_mean=statistics.mean(r["train_bce"] for r in matches),
            baseline_dev_bce_mean=statistics.mean(r["baseline_dev_bce"] for r in matches)))
    return sorted(results, key=lambda r: (r["dev_bce_mean"], r["configuration"]))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_report(output, settings, ranking, records, selection, tests):
    chosen = ranking[0]
    lines = ["# Unfiltered stint MLP experiment", "",
        "All source stints are retained, including ties, short intervals, and garbage time. "
        "Targets are home win=1, tie=0.5, loss=0; every stint contributes equally to BCE.", "",
        "The shared 507→64→32 player encoder mean-pools each five-player lineup. "
        "A 128→64→32→1 shared scorer compares home/away embeddings in both orders, "
        "then adds a learned home bias. There are 44,962 parameters and no score, clock, or duration inputs.", "",
        "Player features use the exact project feature list and same-season final profiles. "
        "Continuous features are clipped at training-only 3rd/97th percentiles, imputed, and standardized. "
        "Binary indicators retain their 0/1 values. Every other feature is clipped and standardized. "
        "Each seed has its own preprocessing state.", "",
        f"Seeds: {settings['seeds']}; random 70/15/15 stint splits reused for every configuration. "
        f"Games may span partitions. Adam uses a fixed learning rate of {settings['learning_rate']:g}, "
        f"batch size {settings['batch_size']}, L2 on weight matrices only, "
        f"up to {settings['epochs']} epochs, and patience {settings['patience']} "
        f"with min_delta={settings['min_delta']:g}. "
        "Each checkpoint minimizes dev BCE; epoch zero is an eligible initialization baseline.", "",
        "## Development ranking", "",
        "Standard deviations are sample standard deviations across the three splits. "
        "Accuracy is computed only on decisive stints; BCE includes ties.", "",
        "| Configuration | Dropout | L2 | Mean dev BCE ± SD | Mean decisive accuracy |",
        "|---|---:|---:|---:|---:|"]
    for row in ranking:
        accuracy = row["dev_decisive_accuracy_mean"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {row['configuration']} | {row['dropout']:g} | {row['l2']:g} | "
                     f"{row['dev_bce_mean']:.6f} ± {row['dev_bce_std']:.6f} | {accuracy_text} |")
    lines.extend(["", "## Selected configuration and test results", "",
        f"Selected **{chosen['configuration']}** (dropout={chosen['dropout']:g}, L2={chosen['l2']:g}) "
        "using the lowest mean dev BCE. Selection was written before evaluating any test predictions or metrics.", "",
        "| Seed | Selected epoch | Test BCE | Constant BCE | Decisive accuracy | Test stints |",
        "|---|---:|---:|---:|---:|---:|"])
    for row in tests:
        score = row["metrics"]["model"]
        baseline = row["metrics"]["constant_baseline"]
        accuracy = score["decisive_accuracy"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {row['seed']} | {row['metrics']['checkpoint_epoch']} | {score['bce']:.6f} | "
                     f"{baseline['bce']:.6f} | {accuracy_text} | {score['examples']:,} |")
    bce = [r["metrics"]["model"]["bce"] for r in tests]
    baseline_bce = [r["metrics"]["constant_baseline"]["bce"] for r in tests]
    lines.extend(["", f"Mean test BCE: **{statistics.mean(bce):.6f} ± "
        f"{statistics.stdev(bce) if len(bce)>1 else 0.:.6f}**; "
        f"mean constant-baseline BCE: **{statistics.mean(baseline_bce):.6f}**.", "",
        "With soft tie labels, sigmoid outputs estimate an expected outcome score "
        "P(home win)+0.5×P(tie), rather than a separate tie probability.", "",
        "These are retrospective same-season-profile, random-stint-split results. "
        "They measure this experiment's held-out stint performance rather than future-game forecasting.", "",
        "Detailed artifacts: `ranking.csv`, `runs.csv`, `selection.json`, `test_summary.json`, "
        "and per-run configs, checkpoints, history CSVs, learning curves, and metrics.", ""])
    (Path(output) / "RESULTS.md").write_text("\n".join(lines))


def sweep(data_dir, output, settings, *, resume=False, max_runs=None):
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep data and sweep output separate")
    grids = configurations(settings)
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Choose a fresh output directory or use --resume")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "sweep_config.json").exists():
        if read_json(output / "sweep_config.json") != settings:
            raise ValueError("Existing sweep settings differ")
    else:
        write_json(output / "sweep_config.json", settings)
    started, records = time.monotonic(), []
    for seed in settings["seeds"]:
        directory = data_dir / f"seed_{seed}"
        values, manifest, state = load_profiles(directory)
        train = load_partition(directory, "train", len(values))
        dev = load_partition(directory, "dev", len(values))
        ensure_disjoint(train, dev)
        dataset = (torch.from_numpy(values), manifest, state, train, dev,
                   tensor_partition(train), tensor_partition(dev))
        for grid in grids:
            run_dir = output / grid["id"] / f"seed_{seed}"
            print(f"\n{grid['id']} seed={seed} dropout={grid['dropout']} L2={grid['l2']}", flush=True)
            measured = run(directory, run_dir, training_config(settings, grid, seed),
                           resume=resume, dataset=dataset)
            records.append(dict(configuration=grid["id"], seed=seed, dropout=grid["dropout"], l2=grid["l2"],
                best_epoch=measured["best_epoch"], last_epoch=measured["last_epoch"],
                train_bce=measured["train"]["model"]["bce"], dev_bce=measured["dev"]["model"]["bce"],
                dev_decisive_accuracy=measured["dev"]["model"]["decisive_accuracy"],
                baseline_dev_bce=measured["dev"]["constant_baseline"]["bce"],
                elapsed_seconds=measured["elapsed_seconds"]))
            write_csv(output / "runs.csv", records)
            write_json(output / "progress.json", dict(completed_runs=len(records),
                total_runs=len(grids)*len(settings["seeds"]), test_evaluated=False))
            if max_runs is not None and len(records) >= max_runs:
                print("Stopped at requested --max-runs; test remains unevaluated.", flush=True)
                return records
    ranking = summarize(records, grids, settings["seeds"])
    write_csv(output / "ranking.csv", ranking)
    chosen = ranking[0]
    selection = dict(selected_configuration=chosen["configuration"], dropout=chosen["dropout"], l2=chosen["l2"],
        criterion="lowest mean dev BCE over matching seeds; config ID breaks exact ties", seeds=settings["seeds"],
        selected_at_utc=datetime.now(timezone.utc).isoformat(), ranking=ranking,
        test_evaluated_at_selection=False,
        checkpoint_sha256={str(seed): digest(output / chosen["configuration"] / f"seed_{seed}" / "best.pt")
                           for seed in settings["seeds"]})
    selection_path = output / "selection.json"
    if selection_path.exists():
        existing = read_json(selection_path)
        if any(existing[key] != selection[key] for key in selection if key != "selected_at_utc"):
            raise ValueError("Frozen selection differs from completed dev results")
        selection = existing
    else:
        write_json(selection_path, selection)
    tests = []
    for seed in settings["seeds"]:
        test_result = evaluate_test(data_dir / f"seed_{seed}", output / chosen["configuration"] / f"seed_{seed}")
        tests.append(dict(seed=seed, metrics=test_result))
    test_values = [r["metrics"]["model"]["bce"] for r in tests]
    summary = dict(configuration=chosen["configuration"], results=tests,
        test_bce_mean=statistics.mean(test_values),
        test_bce_std=statistics.stdev(test_values) if len(test_values)>1 else 0.)
    write_json(output / "test_summary.json", summary)
    make_report(output, settings, ranking, records, selection, tests)
    write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(records),
        test_evaluated=True, selected_configuration=chosen["configuration"],
        invocation_elapsed_seconds=time.monotonic()-started))
    print(f"\nSelected {chosen['configuration']}: mean dev BCE={chosen['dev_bce_mean']:.6f}; "
          f"mean test BCE={summary['test_bce_mean']:.6f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Prepare data if it does not exist")
    parser.add_argument("--max-runs", type=int, help="Optional partial-run limit; does not evaluate test")
    args = parser.parse_args()
    settings = read_json(args.config)
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs must be positive")
    if args.prepare and not args.data_dir.exists():
        from .prepare import prepare
        prepare(args.data_dir, seeds=tuple(settings["seeds"]))
    sweep(args.data_dir, args.output_dir, settings, resume=args.resume, max_runs=args.max_runs)


if __name__ == "__main__":
    main()
