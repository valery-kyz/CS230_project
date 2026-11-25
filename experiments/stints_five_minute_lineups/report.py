"""Report models supplied with every actual on-court matchup in each window."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_five_minute_windows.metrics import calibration_bins


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_PARENT = EXPERIMENT.parent / "stints_five_minute_windows/outputs/seed_42"
ORDER = ("linear", "attention", "linear_encoder", "attention_residual")
LABELS = {"linear": "Linear player scores", "attention": "Original stint attention",
          "linear_encoder": "Linear encoder + attention", "attention_residual": "Linear + attention correction"}


def _read(path):
    return json.loads(Path(path).read_text())


def _number(value):
    return "—" if value is None else f"{value:.4f}"


def _predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("predictions", "target", "game_ids", "start_tenths", "end_tenths")}


def paired_comparison(current, previous, *, replicates=1000, seed=42):
    """Compare saved predictions only after proving identical windows/labels."""
    for key in ("target", "game_ids", "start_tenths", "end_tenths"):
        if not np.array_equal(current[key], previous[key]):
            raise ValueError(f"Parent and corrected {key} must match exactly before comparison")
    games, inverse = np.unique(current["game_ids"], return_inverse=True)
    count = np.bincount(inverse)
    actual = current["target"].astype(float)
    old = np.square(previous["predictions"].astype(float)-actual)
    new = np.square(current["predictions"].astype(float)-actual)
    improvement = np.bincount(inverse, weights=old-new)
    random = np.random.default_rng(seed)
    draws = random.integers(0, len(games), size=(replicates, len(games)))
    samples = improvement[draws].sum(1)/count[draws].sum(1)
    return dict(unit="game", games=len(games), windows=len(actual), seed=seed,
                parent_mse=float(old.mean()), corrected_mse=float(new.mean()),
                mse_improvement=float((old-new).mean()),
                mse_improvement_ci95=np.quantile(samples, [.025, .975]).tolist(),
                window_ids_and_targets_identical=True)


def write_report(output_dir, *, parent_output=DEFAULT_PARENT):
    output, previous = Path(output_dir).resolve(), Path(parent_output).resolve()
    rows = []
    for variant in ORDER:
        folder = output/variant
        if not (folder/"metrics.json").exists():
            continue
        row = _read(folder/"metrics.json")
        row["variant"], row["label"] = variant, LABELS[variant]
        if (folder/"test_metrics.json").exists():
            row["test"] = _read(folder/"test_metrics.json")
        if "test" in row:
            current = _predictions(folder/"test_predictions.npz")
            row["calibration"] = calibration_bins(current["predictions"], current["target"])
            old_path = previous/variant/"test_predictions.npz"
            if old_path.exists():
                config = _read(folder/"config.json")
                row["start_only_comparison"] = paired_comparison(
                    current, _predictions(old_path), seed=config.get("settings", {}).get("seed", 42))
        rows.append(row)
    if not rows:
        raise ValueError("No completed model metrics")
    complete = len(rows) == len(ORDER) and all("test" in row for row in rows)
    report = dict(status="complete" if complete else "partial", task="conditional_on_observed_rotations",
                  parent_output=str(previous), test_inference_performed=False, models=rows)
    _plots(output, rows)
    _markdown(output, report)
    (output/"report_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def _plots(output, rows):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/five_minute_windows_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    positions = np.arange(len(rows))
    labels = [row["label"].replace(" + ", " +\n") for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    old = [row.get("start_only_comparison", {}).get("parent_mse", np.nan) for row in rows]
    new = [(row.get("test") or row["dev"])["mse"] for row in rows]
    axes[0].bar(positions-.18, old, width=.36, label="Starting lineups only", color="#c87531")
    axes[0].bar(positions+.18, new, width=.36, label="All actual matchups", color="#347fa7")
    baseline = (rows[0].get("test") or rows[0]["dev"]).get("constant_baseline", {})
    if baseline:
        axes[0].axhline(baseline["mse"], ls="--", color="#777777", label="Constant")
    axes[0].set_ylabel("Five-minute margin MSE")
    axes[0].legend(fontsize=8)
    correlation = [(row.get("test") or row["dev"]).get("pearson_r") for row in rows]
    axes[1].bar(positions, [value or 0 for value in correlation], color="#347fa7")
    for i, value in enumerate(correlation):
        if value is not None:
            axes[1].annotate(f"{value:.3f}", (i, value), xytext=(0,4), textcoords="offset points", ha="center")
    axes[1].set_ylabel("Prediction–outcome Pearson correlation")
    for axis in axes:
        axis.set_xticks(positions, labels, fontsize=9)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.margins(y=.15)
    fig.suptitle("Five-minute scores conditional on actual on-court lineups\nSame shuffled games and window labels as the starting-lineup experiment")
    fig.tight_layout(); fig.savefig(output/"comparison.png", dpi=170); plt.close(fig)

    ncols = min(len(rows), 2); nrows = math.ceil(len(rows)/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5*ncols, 3.8*nrows), squeeze=False)
    for axis, row in zip(axes.flat, rows):
        history = pd.read_csv(output/row["variant"]/"history.csv")
        epochs = history.epoch.to_numpy()+1
        axis.plot(epochs, history.mse, label="Train MSE", color="#347fa7")
        axis.plot(epochs, history.val_mse, label="Dev MSE", color="#c87531")
        axis.axvline(row["best_epoch"], ls="--", color="#777777", label="Selected epoch")
        baseline = row["dev"].get("constant_baseline", {})
        if baseline:
            axis.axhline(baseline["mse"], ls=":", color="#777777", label="Constant dev")
        axis.set(title=row["label"], xlabel="Epoch", ylabel="Five-minute margin MSE")
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(rows):]:
        axis.axis("off")
    fig.tight_layout(); fig.savefig(output/"learning_curves.png", dpi=170); plt.close(fig)


def _markdown(output, report):
    rows = report["models"]
    lines = ["# Actual on-court lineups in five-minute windows", "",
             "Each window includes every actual 5-vs-5 matchup that overlapped it. The same shared model processes each matchup, "
             "and predictions are summed with weights equal to overlap seconds divided by 300. "
             "This retains players who enter after the window begins and preserves who actually faced whom.", "",
             "These estimates are **conditional on observed lineups and durations**. Those rotations are known for the historical evaluation; "
             "an advance prediction would require planned or predicted rotations. No inside-window score snapshots are model inputs: "
             "every matchup receives only the window's starting score and clock.", "",
             "The five-minute horizon, one-minute stride, exact point labels, and shuffled whole-game assignments are unchanged from the parent experiment. "
             "All source stints are used without a duration, tie, or garbage-time cutoff. "
             "Player statistics are previous-season regular-season profiles, with preprocessing refitted on unique players in training segments only.", "",
             f"Report status: **{report['status']}**. This report reads saved predictions and does not run inference or select checkpoints.", "",
             "| Model | Selected epoch | Dev MSE | Test MSE | Test correlation | Test R² vs training mean |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        test = row.get("test", {})
        lines.append(f"| {row['label']} | {row['best_epoch']} | {_number(row['dev']['mse'])} | "
                     f"{_number(test.get('mse'))} | {_number(test.get('pearson_r'))} | {_number(test.get('r2'))} |")
    baseline = (rows[0].get("test") or rows[0]["dev"]).get("constant_baseline", {})
    if baseline:
        lines += ["", f"Constant baseline: MSE **{baseline['mse']:.4f}**, RMSE **{baseline['rmse']:.4f} points**."]
    paired = [row for row in rows if "start_only_comparison" in row]
    if paired:
        lines += ["", "| Model | Starting-lineup test MSE | All-matchup test MSE | Paired MSE improvement | 95% game-bootstrap interval |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for row in paired:
            p = row["start_only_comparison"]; low, high = p["mse_improvement_ci95"]
            lines.append(f"| {row['label']} | {p['parent_mse']:.4f} | {p['corrected_mse']:.4f} | "
                         f"{p['mse_improvement']:.4f} | [{low:.4f}, {high:.4f}] |")
        lines += ["", "Paired comparisons require byte-identical game/window IDs and targets. Positive improvement means lower error. "
                  "Bootstrap resamples whole games because adjacent windows overlap by 80%. "
                  "The corrected model receives actual rotations, so this comparison does not demonstrate improved pre-window forecasting."]
    lines += ["", "![Comparison](comparison.png)", "", "![Learning curves](learning_curves.png)", "",
              "Saved evidence: [summary.json](summary.json), [report_summary.json](report_summary.json), [frozen_models.json](frozen_models.json)."]
    (output/"RESULTS.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--parent-output", type=Path, default=DEFAULT_PARENT)
    args = parser.parse_args()
    write_report(args.output_dir, parent_output=args.parent_output)


if __name__ == "__main__":
    main()
