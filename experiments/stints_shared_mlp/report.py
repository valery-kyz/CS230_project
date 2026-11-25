"""Compare frozen scoring runs using common point-space metrics, not raw losses."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_shared_mlp_matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import DURATION_BINS


LOSS_ORDER = ("duration_huber", "poisson", "negative_binomial")
LOSS_LABELS = dict(duration_huber="Duration Huber", poisson="Poisson", negative_binomial="Negative binomial")
COLORS = dict(duration_huber="#2563eb", poisson="#d97706", negative_binomial="#15803d")
TARGETS = ("home", "away", "diff")
PARTITIONS = ("train", "dev", "test")


def _read(path):
    return json.loads(Path(path).read_text())


def _number(value, name, *, nonnegative=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (nonnegative and value < 0)):
        raise ValueError(f"{name} must be a finite {'nonnegative ' if nonnegative else ''}number")
    return float(value)


def _validate_metrics(metrics, name):
    count = metrics.get("examples")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{name} requires a positive example count")
    _number(metrics.get("joint_mse"), f"{name}.joint_mse", nonnegative=True)
    for target in TARGETS:
        for key in ("mse", "rmse", "mae", "bias", "actual_mean", "predicted_mean"):
            _number(metrics.get(target, {}).get(key), f"{name}.{target}.{key}", nonnegative=key in {"mse", "rmse", "mae"})


def _policy_label(policy):
    return ("Chronological" if policy == "chronological" else "Shuffled stints"
            if policy in {"random_stint_once", "random_stint_once_subset"} else policy)


def _discover(root):
    runs = []
    for metric_path in sorted(root.rglob("metrics.json")):
        directory = metric_path.parent
        if not (directory / "config.json").is_file():
            continue
        config, metrics = _read(directory / "config.json"), _read(metric_path)
        loss = config.get("loss_name")
        if loss not in LOSS_ORDER:
            continue
        policy = config.get("split_policy", metrics.get("split_policy", "chronological"))
        if metrics.get("loss_name", loss) != loss or metrics.get("split_policy", policy) != policy:
            raise ValueError(f"{directory}: configuration and metric identities disagree")
        if "dev" not in metrics or "train" not in metrics:
            raise ValueError(f"{directory}: completed train and dev metrics are required")
        for partition in PARTITIONS:
            if partition not in metrics:
                continue
            result = metrics[partition]
            _validate_metrics(result.get("metrics", {}), f"{directory}/{partition}")
            if "constant_rate_baseline" in result:
                _validate_metrics(result["constant_rate_baseline"], f"{directory}/{partition}/baseline")
        runs.append(dict(directory=directory, name=str(directory.relative_to(root)), config=config,
                         metrics=metrics, loss=loss, policy=policy, seed=config.get("seed")))
    if not runs:
        raise ValueError(f"No completed shared-MLP runs found under {root}")
    runs.sort(key=lambda row: (row["policy"] != "chronological", row["policy"],
                               str(row["seed"]), LOSS_ORDER.index(row["loss"]), row["name"]))
    # Loss comparisons within a partition must retain the same training baseline.
    matched = {}
    for row in runs:
        key = row["policy"], row["seed"]
        for field in ("initial_weight_sha256", "baseline_rates_per_minute", "split_manifest_id"):
            value = row["config"].get(field)
            if value is None:
                continue
            reference = matched.setdefault((key, field), value)
            if reference != value:
                raise ValueError(f"{key}: matched runs disagree on {field}")
        for partition in PARTITIONS:
            if partition not in row["metrics"]:
                continue
            baseline = row["metrics"][partition].get("constant_rate_baseline")
            if baseline is not None:
                reference = matched.setdefault((key, partition, "baseline"), baseline)
                if reference != baseline:
                    raise ValueError(f"{key}: {partition} baseline differs across loss runs")
    return runs


def _comparison_rows(runs):
    rows = []
    for run in runs:
        for partition in PARTITIONS:
            if partition not in run["metrics"]:
                continue
            result = run["metrics"][partition]
            choices = [("model", result["metrics"])]
            if "constant_rate_baseline" in result:
                choices.append(("constant_rate_baseline", result["constant_rate_baseline"]))
            for predictor, values in choices:
                row = dict(run=run["name"], split_policy=run["policy"], loss_name=run["loss"],
                           seed=run["seed"], partition=partition, predictor=predictor,
                           examples=values["examples"], best_epoch=run["metrics"].get("best_epoch"),
                           joint_mse=values["joint_mse"])
                for target in TARGETS:
                    row.update({f"{target}_{key}": values[target][key]
                                for key in ("mse", "rmse", "mae", "bias", "actual_mean", "predicted_mean")})
                rows.append(row)
    return rows


def _winners(runs):
    groups = {}
    for run in runs:
        groups.setdefault((run["policy"], run["seed"]), []).append(run)
    return [min(group, key=lambda row: (row["metrics"]["dev"]["metrics"]["joint_mse"], row["name"]))
            for group in groups.values()]


def _history(run):
    path = run["directory"] / "history.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None
    result = {}
    required = ["epoch", "joint_mse", "val_joint_mse", *[f"val_{target}_mse" for target in TARGETS]]
    for key in required:
        if key not in rows[0]:
            raise ValueError(f"{path}: missing common learning-curve metric {key}")
        result[key] = np.asarray([_number(float(row[key]), f"{path}:{key}", nonnegative=True)
                                  for row in rows], np.float64)
    result["epoch"] += 1
    return result


def _plot_learning_curves(root, runs):
    policies = list(dict.fromkeys(row["policy"] for row in runs))
    figure, axes = plt.subplots(len(policies), 4, figsize=(18, 4.1 * len(policies)), squeeze=False)
    for row_index, policy in enumerate(policies):
        selected = [row for row in runs if row["policy"] == policy]
        found = False
        for run in selected:
            history = _history(run)
            if history is None:
                continue
            found = True
            label = LOSS_LABELS[run["loss"]]
            if len({row["seed"] for row in selected}) > 1:
                label += f" (seed {run['seed']})"
            color = COLORS[run["loss"]]
            axes[row_index, 0].plot(history["epoch"], history["joint_mse"], color=color,
                                    linestyle="--", alpha=.55)
            axes[row_index, 0].plot(history["epoch"], history["val_joint_mse"], color=color, label=label)
            for column, target in enumerate(TARGETS, 1):
                axes[row_index, column].plot(history["epoch"], np.sqrt(history[f"val_{target}_mse"]),
                                             color=color, label=label)
            best_epoch = run["metrics"].get("best_epoch")
            if best_epoch is not None:
                best = np.flatnonzero(history["epoch"] == best_epoch)
                if len(best):
                    axes[row_index, 0].scatter(best_epoch, history["val_joint_mse"][best[0]], color=color, s=24, zorder=3)
        for column, axis in enumerate(axes[row_index]):
            title = "Joint MSE: train dashed, dev solid" if column == 0 else f"Dev {TARGETS[column - 1]} RMSE"
            axis.set_title(f"{_policy_label(policy)}\n{title}", fontsize=10)
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Points squared" if column == 0 else "Points")
            axis.grid(alpha=.2)
            if found:
                axis.legend(fontsize=8)
            else:
                axis.text(.5, .5, "history.csv unavailable", ha="center", va="center", transform=axis.transAxes)
    figure.suptitle("Common point-space metrics; raw Huber / Poisson / NB objectives are not comparable", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "learning_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_duration_buckets(root, runs):
    panels = []
    for policy in dict.fromkeys(row["policy"] for row in runs):
        for partition in ("dev", "test"):
            selected = [row for row in runs if row["policy"] == policy and partition in row["metrics"]]
            if selected:
                panels.append((policy, partition, selected))
    figure, axes = plt.subplots(len(panels), 6, figsize=(23, 3.5 * len(panels)), squeeze=False)
    labels = [label for label, _, _ in DURATION_BINS]
    x = np.arange(len(labels))

    def values(buckets, target, metric):
        return [buckets.get(label, {}).get(target, {}).get(metric, np.nan) for label in labels]

    for row_index, (policy, partition, selected) in enumerate(panels):
        for run in selected:
            buckets = run["metrics"][partition].get("duration_buckets", {})
            label = LOSS_LABELS[run["loss"]]
            if len({row["seed"] for row in selected}) > 1:
                label += f" ({run['seed']})"
            for offset, metric in ((0, "rmse"), (3, "bias")):
                for column, target in enumerate(TARGETS):
                    axes[row_index, offset + column].plot(x, values(buckets, target, metric),
                                                          marker="o", markersize=3, label=label,
                                                          color=COLORS[run["loss"]])
        baseline = selected[0]["metrics"][partition].get("constant_rate_baseline_duration_buckets", {})
        for column, axis in enumerate(axes[row_index]):
            metric = "rmse" if column < 3 else "bias"
            target = TARGETS[column % 3]
            if baseline:
                axis.plot(x, values(baseline, target, metric), linestyle="--", color="#525252", label="Rate baseline")
            if metric == "bias":
                axis.axhline(0, color="#737373", linewidth=.7, alpha=.5)
            axis.set_title(f"{_policy_label(policy)} / {partition}\n{target} {metric.upper() if metric == 'rmse' else 'bias'}", fontsize=10)
            axis.set_xticks(x, labels, rotation=40, ha="right", fontsize=8)
            axis.set_xlabel("Stint duration")
            axis.set_ylabel("Points" + (" (predicted − actual)" if metric == "bias" else ""))
            axis.grid(alpha=.2)
            axis.legend(fontsize=7)
    figure.suptitle("Errors and mean prediction bias by duration; empty buckets are gaps", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "duration_buckets.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _markdown(runs, winners):
    lines = ["# Shared-weight stint scoring: loss comparison", "",
             "All rankings use common, unweighted point-space metrics. Joint MSE is the mean of home, away, and home-minus-away MSE. Raw Huber, Poisson NLL, and negative-binomial NLL values are not compared across families.", "",
             "Checkpoint and loss-family selection use **dev joint MSE only**. Test results describe the frozen runs and do not select the winner.", "",
             "## Dev-selected runs", "",
             "| Split policy | Seed | Selected loss | Dev joint MSE | Best epoch |", "| --- | ---: | --- | ---: | ---: |"]
    for run in winners:
        lines.append(f"| {_policy_label(run['policy'])} | {run['seed']} | {LOSS_LABELS[run['loss']]} | {run['metrics']['dev']['metrics']['joint_mse']:.4f} | {run['metrics'].get('best_epoch', '—')} |")
    for partition in PARTITIONS:
        available = [row for row in runs if partition in row["metrics"]]
        if not available:
            continue
        lines += ["", f"## {partition.capitalize()} metrics", "",
                  "| Split policy | Loss | Seed | N | Home RMSE | Away RMSE | Diff RMSE | Joint MSE | Best epoch |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        baseline_seen = set()
        for run in available:
            result = run["metrics"][partition]
            values = result["metrics"]
            lines.append(f"| {_policy_label(run['policy'])} | {LOSS_LABELS[run['loss']]} | {run['seed']} | {values['examples']:,} | {values['home']['rmse']:.4f} | {values['away']['rmse']:.4f} | {values['diff']['rmse']:.4f} | {values['joint_mse']:.4f} | {run['metrics'].get('best_epoch', '—')} |")
            group = run["policy"], run["seed"]
            if group not in baseline_seen and "constant_rate_baseline" in result:
                baseline_seen.add(group)
                values = result["constant_rate_baseline"]
                lines.append(f"| {_policy_label(run['policy'])} | Constant-rate baseline | {run['seed']} | {values['examples']:,} | {values['home']['rmse']:.4f} | {values['away']['rmse']:.4f} | {values['diff']['rmse']:.4f} | {values['joint_mse']:.4f} | — |")
        if len(available) < len(runs):
            lines += ["", f"{partition.capitalize()} evaluation is available for {len(available)} of {len(runs)} completed runs; missing results are not inferred."]
        lines += ["", "Mean prediction bias (predicted − actual):", "",
                  "| Split policy | Loss | Seed | Home bias | Away bias | Diff bias |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for run in available:
            values = run["metrics"][partition]["metrics"]
            lines.append(f"| {_policy_label(run['policy'])} | {LOSS_LABELS[run['loss']]} | {run['seed']} | {values['home']['bias']:+.4f} | {values['away']['bias']:+.4f} | {values['diff']['bias']:+.4f} |")
    if not any("test" in row["metrics"] for row in runs):
        lines += ["", "Test evaluation is pending. No test metrics were read or inferred by this report."]
    seeds = sorted({str(row["seed"]) for row in runs})
    floors = sorted({row["config"].get("loss_config", {}).get("duration_floor_minutes", .25) * 60 for row in runs})
    lines += ["", "## Protocol and interpretation", "",
              "- Features use same-season final statistics. Both split policies measure retrospective scoring, not a fully pregame forecasting task.",
              "- Shuffled stint partitions can contain stints from the same game on both sides of a boundary. Compare loss families within each policy; chronological and shuffled scores answer different questions.",
              "- Each model predicts home and away scoring rates multiplied by the actual stint duration. Difference is always derived from the two point totals.",
              "- Poisson and negative-binomial likelihoods apply to nonnegative home/away counts. All families share the same duration-aware Huber auxiliary on the signed difference.",
              f"- Huber duration floor(s): {', '.join(f'{value:g}' for value in floors)} seconds. The floor bounds short-stint residual amplification; stints remain included.",
              "- The constant-rate baseline uses total training points divided by total training minutes, separately for home and away, then multiplies those fixed rates by each stint's duration.",
              f"- Seeds represented: {', '.join(seeds)}. " + ("This is a single-seed comparison; loss rankings do not measure initialization uncertainty." if len(seeds) == 1 else "Assess initialization variability within matching split policies before drawing broader conclusions."),
              "", "## Artifacts", "",
              "- [Complete metrics and baselines](comparison.csv)",
              "- [Learning curves](learning_curves.png)",
              "- [Duration-stratified RMSE and bias](duration_buckets.png)", ""]
    return "\n".join(lines)


def run(run_root):
    root = Path(run_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Run root does not exist: {root}")
    runs = _discover(root)
    rows, winners = _comparison_rows(runs), _winners(runs)
    comparison = root / "comparison.csv"
    with comparison.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves = _plot_learning_curves(root, runs)
    buckets = _plot_duration_buckets(root, runs)
    results = root / "RESULTS.md"
    results.write_text(_markdown(runs, winners))
    return dict(run_count=len(runs), test_evaluated_runs=sum("test" in row["metrics"] for row in runs),
                selection_metric="dev_joint_mse", winners=[dict(split_policy=row["policy"], seed=row["seed"],
                    loss_name=row["loss"], run=row["name"], dev_joint_mse=row["metrics"]["dev"]["metrics"]["joint_mse"])
                    for row in winners], results=str(results), comparison=str(comparison),
                learning_curves=str(curves), duration_buckets=str(buckets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run_root), indent=2))


if __name__ == "__main__":
    main()
