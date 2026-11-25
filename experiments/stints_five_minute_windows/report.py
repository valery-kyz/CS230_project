"""Render saved five-minute-window experiment results without fitting models."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import calibration_bins, game_bootstrap_improvement


EXPERIMENT = Path(__file__).resolve().parent
ORDER = ("linear", "attention", "linear_encoder", "attention_residual")
LABELS = {
    "linear": "Linear player features",
    "attention": "Original stint attention",
    "linear_encoder": "Linear encoder + attention",
    "attention_residual": "Linear + attention correction",
}
SHORT_LABELS = {
    "linear": "Linear player\nfeatures",
    "attention": "Original stint\nattention",
    "linear_encoder": "Linear encoder\n+ attention",
    "attention_residual": "Linear + attention\ncorrection",
}


def _read(path):
    return json.loads(Path(path).read_text())


def _metric(row, split):
    value = row.get(split, row.get("splits", {}).get(split))
    return value.get("model", value) if isinstance(value, dict) else None


def _number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def _predictions(folder, split):
    path = folder / f"{split}_predictions.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        aliases = dict(predictions=("predictions", "prediction", "predicted", "points"),
                       target=("target", "targets", "target_margin", "margin"),
                       game_ids=("game_ids", "game_id"))
        result = {}
        for name, candidates in aliases.items():
            key = next((key for key in candidates if key in archive), None)
            if key is None:
                raise ValueError(f"{path} lacks {name}")
            result[name] = archive[key].copy()
    return result


def _constant(row, split, config):
    metrics = _metric(row, split) or {}
    baseline = metrics.get("constant_baseline", {})
    if not baseline:
        baseline = row.get(split, {}).get("constant_baseline", {})
    return baseline.get("prediction", config.get("train_mean", config.get("training_mean")))


def write_report(output_dir, *, bootstrap_replicates=1000):
    """Write Markdown and figures from immutable saved metrics/predictions.

    Supports a dev-only report while models are being prepared. A report is
    called complete only when all four models contain saved test metrics.
    This function never loads a network or reads raw held-out feature tensors.
    """
    output = Path(output_dir).resolve()
    rows = []
    for variant in ORDER:
        folder = output / variant
        if not (folder / "metrics.json").exists():
            continue
        row = _read(folder / "metrics.json")
        row["variant"] = variant
        # Training metrics participate in the frozen-model manifest. Test
        # evaluation writes a separate artifact after every checkpoint freezes.
        if (folder / "test_metrics.json").exists():
            row["test"] = _read(folder / "test_metrics.json")
        config = _read(folder / "config.json") if (folder / "config.json").exists() else {}
        rows.append(dict(row=row, folder=folder, config=config))
    if not rows:
        raise ValueError("No saved model metrics found; run training first")
    tested = all(_metric(item["row"], "test") is not None for item in rows)
    complete = tested and len(rows) == len(ORDER)
    evaluation_split = "test" if tested else "dev"
    status = "complete" if complete else "partial_models" if tested else "dev_only"
    generated = dict(status=status, evaluation_split=evaluation_split,
                     test_inference_performed=False, models=[])
    for item in rows:
        row, folder, config = item["row"], item["folder"], item["config"]
        saved = _predictions(folder, evaluation_split)
        item["prediction_data"] = saved
        record = dict(variant=row["variant"], label=LABELS[row["variant"]],
                      best_epoch=row.get("best_epoch"), parameter_count=row.get("parameter_count", config.get("parameter_count")),
                      train=_metric(row, "train"), dev=_metric(row, "dev"), test=_metric(row, "test"))
        if saved is not None:
            record["calibration"] = calibration_bins(saved["predictions"], saved["target"])
            constant = _constant(row, evaluation_split, config)
            if tested and constant is not None:
                record["game_bootstrap"] = game_bootstrap_improvement(
                    saved["predictions"], saved["target"], saved["game_ids"], constant,
                    replicates=bootstrap_replicates)
        generated["models"].append(record)
    _plots(output, rows, generated)
    _markdown(output, rows, generated)
    (output / "report_summary.json").write_text(json.dumps(generated, indent=2, allow_nan=False) + "\n")
    return generated


def _plots(output, items, report):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/five_minute_windows_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["models"]
    positions = np.arange(len(rows))
    split = report["evaluation_split"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for offset, partition, color in ((-.18, "dev", "#c87531"), (.18, "test", "#347fa7")):
        heights = [row[partition]["rmse"] if row[partition] else np.nan for row in rows]
        bars = axes[0].bar(positions+offset, heights, width=.34, label=partition.title(), color=color)
        for bar, value in zip(bars, heights):
            if math.isfinite(value):
                axes[0].annotate(f"{value:.3f}", (bar.get_x()+bar.get_width()/2., value),
                                 xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    baseline = rows[0][split].get("constant_baseline", {})
    if "rmse" in baseline:
        axes[0].axhline(baseline["rmse"], ls="--", color="#777777", label=f"Constant ({split})")
    correlation = [row[split].get("pearson_r") for row in rows]
    axes[1].bar(positions, [value if value is not None else 0. for value in correlation], color="#347fa7")
    for index, value in enumerate(correlation):
        if value is not None:
            axes[1].annotate(f"{value:.3f}", (index, value), xytext=(0, 4),
                             textcoords="offset points", ha="center", fontsize=9)
    for axis in axes:
        axis.set_xticks(positions, [SHORT_LABELS[row["variant"]] for row in rows], fontsize=9)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.margins(y=.15)
    axes[0].set_ylabel("Five-minute margin RMSE (points)")
    axes[0].legend(fontsize=9)
    axes[1].set_ylabel(f"{split.title()} prediction–outcome Pearson correlation")
    fig.suptitle("Five-minute forecasts from window-start information\nGame-disjoint random split; one-minute stride")
    fig.tight_layout(); fig.savefig(output / "comparison.png", dpi=170); plt.close(fig)

    ncols = 2 if len(rows) > 1 else 1
    nrows = math.ceil(len(rows)/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5*ncols, 3.8*nrows), squeeze=False)
    for axis, item in zip(axes.flat, items):
        row, folder = item["row"], item["folder"]
        path = folder / "history.csv"
        if path.exists():
            history = pd.read_csv(path)
            epoch = history["epoch"].to_numpy() if "epoch" in history else np.arange(len(history))
            if len(epoch) and epoch[0] == 0:
                epoch = epoch + 1
            for candidates, label, color in ((("mse", "train_mse", "loss"), "Train MSE", "#347fa7"),
                                              (("val_mse", "dev_mse", "val_loss"), "Dev MSE", "#c87531")):
                key = next((key for key in candidates if key in history), None)
                if key:
                    axis.plot(epoch, history[key], label=label, color=color)
            best = row.get("best_epoch")
            if best is not None:
                axis.axvline(best, ls="--", color="#666666", lw=1, label="Selected epoch")
        baseline = (_metric(row, "dev") or {}).get("constant_baseline", {})
        if "mse" in baseline:
            axis.axhline(baseline["mse"], ls=":", color="#777777", label="Constant dev MSE")
        axis.set(title=LABELS[row["variant"]], xlabel="Epoch", ylabel="Five-minute margin MSE")
        axis.grid(alpha=.2)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(rows):]:
        axis.axis("off")
    fig.tight_layout(); fig.savefig(output / "learning_curves.png", dpi=170); plt.close(fig)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5*ncols, 3.8*nrows), squeeze=False)
    for axis, row in zip(axes.flat, rows):
        groups = row.get("calibration", [])
        if groups:
            x = np.array([group["predicted_mean"] for group in groups])
            y = np.array([group["observed_mean"] for group in groups])
            sizes = np.array([group["count"] for group in groups], dtype=float)
            sizes = 35. + 100.*sizes/max(sizes.max(), 1.)
            axis.plot(x, y, color="#347fa7", alpha=.5)
            axis.scatter(x, y, s=sizes, color="#347fa7", edgecolors="white", zorder=3)
            lower, upper = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
            padding = max((upper-lower)*.1, .2)
            axis.plot([lower-padding, upper+padding], [lower-padding, upper+padding],
                      color="#777777", ls="--", label="Perfect calibration")
            axis.legend(fontsize=8)
        axis.set(title=LABELS[row["variant"]], xlabel="Mean predicted margin (points)",
                 ylabel="Mean observed margin (points)")
        axis.grid(alpha=.2)
    for axis in list(axes.flat)[len(rows):]:
        axis.axis("off")
    fig.suptitle(f"{split.title()} prediction groups\nOverlapping windows; group counts are not independent sample sizes", fontsize=11)
    fig.tight_layout(); fig.savefig(output / "calibration.png", dpi=170); plt.close(fig)


def _markdown(output, items, report):
    rows, split = report["models"], report["evaluation_split"]
    lines = ["# Five-minute sliding-window model comparison", "",
             "The task is to predict the next five game-clock minutes from information available at the window start. "
             "It measures a game-state forecast that includes uncertainty about subsequent substitutions; it does not isolate a fixed lineup's impact.", "",
             "Windows have a five-minute horizon and one-minute stride, with regulation starts at minutes 0 through 43. "
             "Whole games are shuffled once into train/dev/test; every window from a game stays in the same partition. "
             "This is a random game holdout, not a chronological future-season test.", "",
             "The 452 player features use the previous season's regular-season profiles, with train-only preprocessing. "
             "The default target seasons are 2021–22 through 2025–26; 2020–21 supplies the first prior. "
             "All source stints contribute to score reconstruction, including short, tied, and garbage-time stints. "
             "No 120-second duration cutoff is applied. Inputs contain starting lineups and score/clock; actual future minutes and co-play are excluded.", "",
             "Adjacent windows overlap by 80%. Bootstrap intervals below resample entire games, keeping correlated windows together. "
             "The baseline always predicts the training mean. Points-per-minute errors are the margin errors divided by five (MSE divided by 25).", "",
             f"Report status: **{report['status']}**. The reporting command reads saved predictions and never performs test inference.", "",
             "| Model | Parameters | Selected epoch | Dev RMSE | Test RMSE | Test correlation | Test R² vs training mean |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        test = row["test"] or {}
        lines.append(f"| {row['label']} | {row['parameter_count'] if row['parameter_count'] is not None else '—'} | "
                     f"{row['best_epoch'] if row['best_epoch'] is not None else '—'} | {_number(row['dev']['rmse'])} | "
                     f"{_number(test.get('rmse'))} | {_number(test.get('pearson_r'))} | {_number(test.get('r2'))} |")
    baseline = rows[0][split].get("constant_baseline", {})
    if baseline:
        lines += ["", f"Constant baseline on {split}: RMSE **{baseline['rmse']:.4f} points**, "
                  f"MSE **{baseline['mse']:.4f}**."]
    bootstrap = [row for row in rows if "game_bootstrap" in row]
    if bootstrap:
        lines += ["", "| Model | Test MSE improvement over constant | 95% game-bootstrap interval |",
                  "| --- | ---: | ---: |"]
        for row in bootstrap:
            values = row["game_bootstrap"]
            lower, upper = values["mse_improvement_ci95"]
            lines.append(f"| {row['label']} | {values['mse_improvement']:.4f} | [{lower:.4f}, {upper:.4f}] |")
        lines += ["", "Positive improvement means lower MSE than the constant baseline. "
                  "Intervals describe uncertainty across these held-out games; they do not measure variation across training seeds or future seasons."]
    lines += ["", "![Model comparison](comparison.png)", "", "![Learning curves](learning_curves.png)",
              "", "![Calibration groups](calibration.png)", "", "## Saved evidence", "",
              "- [Machine-readable report](report_summary.json)"]
    for item in items:
        variant = item["row"]["variant"]
        lines.append(f"- [{LABELS[variant]} metrics]({variant}/metrics.json), "
                     f"[configuration]({variant}/config.json), [history]({variant}/history.csv)")
    data_dir = items[0]["config"].get("data_dir")
    if data_dir:
        directory = Path(data_dir)
        for name in ("build_report.json", "split_manifest.json", "feature_manifest.json", "preprocessing.json"):
            path = directory/name
            if path.exists():
                relative = os.path.relpath(path.resolve(), output)
                lines.append(f"- [{name}]({relative})")
    lines += [""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT/"outputs")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args()
    write_report(args.output_dir, bootstrap_replicates=args.bootstrap_replicates)


if __name__ == "__main__":
    main()
