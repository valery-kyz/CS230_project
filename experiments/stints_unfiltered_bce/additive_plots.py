"""Render the saved matched comparison with the additive player baseline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def comparison(output_dir=ROOT / "outputs/additive_player_baseline"):
    output = Path(output_dir)
    path = output / "summary.json"
    if not path.exists():
        print("Additive comparison not ready: finish all fits and test evaluations first.")
        return None
    rows = json.loads(path.read_text())["comparison"]
    if not rows:
        raise ValueError("Comparison has no models")
    metrics = (("decisive_accuracy", "Test decisive accuracy (%)", 100.),
               ("bce", "Test BCE (lower is better)", 1.),
               ("soft_target_mse", "Test soft-target MSE (lower is better)", 1.))
    for row in rows:
        for metric, _, _ in metrics:
            values = [row[f"test_{metric}_{suffix}"] for suffix in ("mean", "std")]
            if not np.isfinite(values).all() or values[1] < 0:
                raise ValueError("Require finite metric means and nonnegative standard deviations")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_unfiltered_bce_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.8), sharey=True)
        y = np.arange(len(rows))
        for ax, (metric, title, factor) in zip(axes, metrics):
            for index, row in enumerate(rows):
                highlight = row["model"] == "Additive player-score MLP"
                ax.errorbar(factor*row[f"test_{metric}_mean"], index,
                            xerr=factor*row[f"test_{metric}_std"], marker="D" if highlight else "o",
                            color="#7B3294" if highlight else "#0072B2", markersize=7 if highlight else 5,
                            capsize=4, linestyle="none", linewidth=1.5)
            ax.set_xlabel(title)
            ax.grid(axis="x", alpha=.2)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(x=.14)
        axes[0].set_yticks(y, [row["model"] for row in rows])
        axes[0].invert_yaxis()
        fig.suptitle("Additive player contributions versus interaction models", fontsize=15, fontweight="bold", y=.985)
        fig.text(.5, .91, "Three matched splits; error bars show sample SD, not confidence intervals. Purple: additive player-score MLP.",
                 ha="center", color="#444444", fontsize=10)
        fig.tight_layout(rect=(0, .02, 1, .88), w_pad=2.5)
        destination = output / "comparison.png"
        fig.savefig(destination, dpi=180)
        plt.close(fig)
    print(f"Saved additive comparison: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/additive_player_baseline")
    args = parser.parse_args()
    comparison(args.output_dir)


if __name__ == "__main__":
    main()
