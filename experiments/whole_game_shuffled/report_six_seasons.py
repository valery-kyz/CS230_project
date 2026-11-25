"""Report completed six-season runs alongside saved three-season results."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .report import ORDER, SHORT_LABELS

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs_6seasons"


def _read(path):
    return json.loads(Path(path).read_text())


def write_report(output_dir=DEFAULT_OUTPUT, previous_dir=ROOT / "outputs"):
    output, previous = Path(output_dir), Path(previous_dir)
    summary, old = _read(output / "summary.json"), _read(previous / "summary.json")
    if summary.get("test_evaluated") is not True or len(summary["seeds"]) != 3:
        raise ValueError("Require completed measured test results from all three split seeds")
    groups = {row["variant"]: row for row in summary["groups"]}
    original = {row["variant"]: row for row in old["groups"]}
    if set(groups) != set(ORDER):
        raise ValueError("Require all six model variants")
    rows = []
    for variant in ORDER:
        group, before = groups[variant], original[variant]
        row = dict(model=variant, parameters=group["parameters"],
                   previous_test_accuracy=before["means"]["test_accuracy"],
                   test_accuracy=group["means"]["test_accuracy"],
                   test_accuracy_sd=group["sample_sd"]["test_accuracy"],
                   dev_accuracy=group["means"]["dev_accuracy"],
                   test_bce=group["means"].get("test_log_loss"),
                   previous_test_bce=before["means"].get("test_log_loss"),
                   test_brier=group["means"].get("test_brier_score"),
                   test_rmse=group["means"].get("test_rmse"))
        rows.append(row)
    prior = []
    for run in summary["per_run"]:
        if run["variant"] != "logistic":
            continue
        directory = Path(run["directory"])
        probability = _read(directory / "config.json")["training_home_win_fraction"]
        with np.load(directory / "test_predictions.npz", allow_pickle=False) as archive:
            y = archive["target_margin"] > 0
        prior.append(dict(seed=run["seed"], home_win_fraction=float(y.mean()),
            accuracy=float(((probability > .5) == y).mean()),
            log_loss=float(-np.mean(y*np.log(probability)+(~y)*np.log1p(-probability)))))
    comparison = dict(status="complete", split_counts=summary["split_counts"], seeds=summary["seeds"],
        seasons=summary["seasons"], coverage=summary["coverage"], models=rows,
        training_prior_baseline=prior,
        interpretation="Different game cohorts/test sets; six-season profiles use corrected profiles_v2 cleaning. Differences do not isolate the effect of more seasons.")
    (output / "comparison_summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    counts = summary["split_counts"]
    lines = ["# Whole-game comparison on six seasons", "",
        f"Seasons: {', '.join(summary['seasons'])}. Each seed uses **{counts['train']:,} train / "
        f"{counts['dev']:,} dev / {counts['test']:,} test games**, with entire games assigned together.", "",
        f"Seeds {summary['seeds']}; unchanged six models and hyperparameters. All 507 player features, "
        "actual individual minutes, and observed co-play remain aligned. Test inference follows frozen dev-selected checkpoints.", "",
        "| Model | Three-season test accuracy | Six-season test accuracy ± SD | Six-season test BCE |",
        "| --- | ---: | ---: | ---: |"]
    for row in rows:
        bce = "—" if row["test_bce"] is None else f"{row['test_bce']:.6f}"
        lines.append(f"| {SHORT_LABELS[row['model']]} | {row['previous_test_accuracy']:.2%} | "
                     f"{row['test_accuracy']:.2%} ± {100*row['test_accuracy_sd']:.2f} pp | {bce} |")
    lines += ["", f"Training-prior constant classifier: mean test accuracy **{np.mean([p['accuracy'] for p in prior]):.2%}**, "
              f"BCE **{np.mean([p['log_loss'] for p in prior]):.6f}**.", "",
        "## Data coverage", "",
        f"Discovered {summary['coverage']['discovered_games']:,} games; retained {summary['coverage']['eligible_games']:,}; "
        f"quarantined {summary['coverage']['quarantined_games']:,} with incomplete/invalid box scores or clock/roster coverage. "
        "See the saved data coverage report for each excluded game and reason.", "",
        "## Interpretation", "",
        "These are retrospective results using same-season final player statistics and actual game minutes/co-play. "
        "The six-season data uses the audited profiles_v2 source-unit corrections, while the saved three-season reference used legacy descriptors. "
        "The training and test cohorts also differ. This comparison therefore does not isolate the causal benefit of adding seasons. "
        "Standard deviations combine split membership and model initialization changes; overlapping random splits are not independent evidence.", "",
        "The original three-season datasets and outputs are preserved. No short-stint cutoff or 55-feature exclusion from the stint experiments is applied here.", "",
        "![Comparison](comparison.png)", "", "![Learning curves](learning_curves.png)", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/whole_game_matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/whole_game_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)
    for index, row in enumerate(rows):
        axes[0].errorbar(100*row["test_accuracy"], index-.1, xerr=100*row["test_accuracy_sd"],
                         fmt="o", capsize=4, color="#2673a6", label="Six seasons ± SD" if index == 0 else None)
        axes[0].plot(100*row["previous_test_accuracy"], index+.1, "D", color="#9c7052", label="Three seasons" if index == 0 else None)
        if row["test_bce"] is not None:
            axes[1].plot(row["test_bce"], index-.1, "o", color="#2673a6")
            axes[1].plot(row["previous_test_bce"], index+.1, "D", color="#9c7052")
    axes[0].set_yticks(range(len(rows)), [SHORT_LABELS[row["model"]] for row in rows]);axes[0].invert_yaxis()
    axes[0].set_xlabel("Test accuracy (%)");axes[1].set_xlabel("Test BCE / log loss")
    axes[0].legend(fontsize=9)
    for axis in axes: axis.grid(axis="x", alpha=.2)
    fig.suptitle("Whole-game models: three versus six seasons\nDifferent cohorts and test sets; six-season source cleaning corrected")
    fig.tight_layout();fig.savefig(output / "comparison.png", dpi=170);plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, variant in zip(axes.flat, ("mean_pool", "cross_minutes", "set_fixed_minutes", "cross_coplay")):
        for row in summary["per_run"]:
            if row["variant"] != variant: continue
            history = _read(Path(row["directory"]) / "history.json")
            axis.plot([h["epoch"] for h in history], [h["dev_log_loss"] for h in history], label=f"Seed {row['seed']}")
        axis.set(title=SHORT_LABELS[variant], xlabel="Epoch", ylabel="Dev BCE");axis.grid(alpha=.2);axis.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output / "learning_curves.png", dpi=170);plt.close(fig)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    write_report(args.output_dir)


if __name__ == "__main__":
    main()
