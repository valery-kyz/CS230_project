"""Plot matched PMA batch-size results on update and data-pass axes."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
COLORS = ("#0072B2", "#D55E00")


def read_json(path):
    return json.loads(Path(path).read_text())


def read_history(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def history_steps(history, steps_per_pass):
    """Old histories lack explicit updates; derive them from complete passes."""
    values = np.asarray([int(row["optimizer_steps"]) if row.get("optimizer_steps")
                         else int(row["epoch"])*steps_per_pass for row in history], dtype=np.int64)
    if not len(values) or values[0] != 0 or np.any(np.diff(values) <= 0):
        raise ValueError("History optimizer updates must start at zero and increase")
    return values


def load_runs(output_dir, reference_dir):
    runs = {}
    for seed in SEEDS:
        pair = []
        for name, base in (("batch256", reference_dir), ("batch1024", output_dir)):
            directory = Path(base) / f"seed_{seed}"
            files = [directory / filename for filename in
                     ("config.json", "metrics.json", "test_metrics.json", "history.csv")]
            if not all(file.is_file() for file in files):
                return None
            config, fit, test = [read_json(file) for file in files[:3]]
            training = config["training"]
            if training["model_config"].get("pooling") != "pma":
                raise ValueError("Batch comparison requires the PMA model")
            if training["batch_size"] != (256 if name == "batch256" else 1024):
                raise ValueError("Unexpected batch-size configuration")
            history = read_history(files[3])
            steps_per_pass = math.ceil(fit["train"]["model"]["examples"] / training["batch_size"])
            pair.append(dict(config=config, fit=fit, test=test, history=history,
                             steps_per_pass=steps_per_pass, steps=history_steps(history, steps_per_pass)))
        old, new = pair
        if (old["config"]["input_sha256"] != new["config"]["input_sha256"]
                or old["test"]["input_sha256"] != new["test"]["input_sha256"]):
            raise ValueError("Batch-size runs do not use matching prepared data and test rows")
        runs[seed] = dict(batch256=old, batch1024=new)
    return runs


def _loss_figure(runs, output, *, axis):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(11, 10.8))
    for row_index, seed in enumerate(SEEDS):
        old, new = [runs[seed][name] for name in ("batch256", "batch1024")]
        for column, split in enumerate(("train", "dev")):
            ax = axes[row_index, column]
            for index, record in enumerate((old, new)):
                x = (record["steps"] if axis == "updates"
                     else np.asarray([int(row["epoch"]) for row in record["history"]]))
                y = np.asarray([float(row[f"{split}_bce"]) for row in record["history"]])
                faint = axis == "updates" and index == 1
                label = ("Batch 256" if index == 0 else
                         "Balanced ~1024 (native passes)" if faint else "Balanced ~1024")
                ax.plot(x, y, color=COLORS[index], linewidth=.9 if faint else 1.4,
                        alpha=.30 if faint else .9, label=label)
                if axis == "passes":
                    best = record["fit"]["best_epoch"]
                    ax.scatter([best], [record["fit"][split]["model"]["bce"]],
                               color=COLORS[index], marker="*", s=75, zorder=4)
            if axis == "updates":
                interval = old["steps_per_pass"]
                end = min(old["steps"][-1], new["steps"][-1])
                grid = np.arange(0, end+1, interval)
                new_values = [float(row[f"{split}_bce"]) for row in new["history"]]
                ax.plot(grid, np.interp(grid, new["steps"], new_values), color=COLORS[1],
                        linewidth=1.4, alpha=.95, label=f"Balanced ~1024 (every {interval} updates)")
            ax.set_title(f"Seed {seed}: {'training' if split == 'train' else 'development'} BCE",
                         fontweight="bold", fontsize=11)
            ax.set_xlabel("Optimizer updates" if axis == "updates" else "Full passes through training data")
            ax.set_ylabel("BCE — lower is better")
            ax.grid(alpha=.2)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .008),
               ncol=3 if axis == "updates" else 2, frameon=False, fontsize=9)
    fig.suptitle("PMA: batch 256 versus balanced batches around 1024", fontsize=15, fontweight="bold", y=.987)
    subtitle = ("Faint orange: all logged passes. Thick orange: interpolation on the shared 329-update grid."
                if axis == "updates" else
                "Native per-pass losses; stars mark dev-selected checkpoints. Selection occurs every 4 new passes.")
    fig.text(.5, .956, subtitle, ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, .045, 1, .94), h_pad=1.8, w_pad=1.6)
    destination = output / ("loss_by_updates.png" if axis == "updates" else "loss_by_passes.png")
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def _test_figure(runs, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5))
    seed_colors = ("#0072B2", "#D55E00", "#009E73")
    for ax, metric in zip(axes, ("bce", "decisive_accuracy")):
        factor = 100. if metric == "decisive_accuracy" else 1.
        samples = [[], []]
        for color, seed in zip(seed_colors, SEEDS):
            values = [factor*runs[seed][name]["test"]["model"][metric]
                      for name in ("batch256", "batch1024")]
            for target, value in zip(samples, values):
                target.append(value)
            ax.plot([0, 1], values, color=color, marker="o", alpha=.8,
                    linewidth=1.3, label=f"Seed {seed}")
        ax.errorbar([0, 1], [statistics.mean(values) for values in samples],
                    yerr=[statistics.stdev(values) for values in samples],
                    color="#111111", marker="D", linestyle="none", markersize=6,
                    capsize=5, linewidth=1.4, label="Mean ± sample SD", zorder=5)
        ax.set_xticks([0, 1], ["Batch 256", "Balanced ~1024"])
        ax.set_xlim(-.3, 1.3)
        ax.set_title("Test BCE" if metric == "bce" else "Test decisive accuracy", fontweight="bold")
        ax.set_ylabel("BCE — lower is better" if metric == "bce" else "Accuracy (%) — higher is better")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", alpha=.2)
        ax.margins(y=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Matched PMA batch-size diagnostic", fontsize=14, fontweight="bold", y=.985)
    fig.text(.5, .925, "Three matching splits; bars show sample SD, not confidence intervals",
             ha="center", color="#444444", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .90), w_pad=2.)
    destination = output / "test_comparison.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def comparison(output_dir=ROOT / "outputs/pma_batch_1024", reference_dir=ROOT / "outputs/attention_pooling/pma"):
    output = Path(output_dir)
    runs = load_runs(output, reference_dir)
    if runs is None:
        print("Batch comparison is not ready: all three fits and test evaluations are required.")
        return None
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_unfiltered_bce_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"}):
        paths = [_loss_figure(runs, output, axis="updates"), _loss_figure(runs, output, axis="passes"),
                 _test_figure(runs, output)]
    for path in paths:
        print(f"Saved PMA batch comparison: {path}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/pma_batch_1024")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs/attention_pooling/pma")
    args = parser.parse_args()
    comparison(args.output_dir, args.reference_dir)


if __name__ == "__main__":
    main()
