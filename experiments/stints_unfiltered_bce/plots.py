"""Plot the development-only dropout/L2 comparison after the sweep finishes."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def comparison(output_dir=ROOT / "outputs", destination=None):
    """Render mean dev BCE ± sample SD, reading no checkpoints or test metrics.

    An unfinished sweep has no ranking.csv; return None so this CLI can be
    invoked safely while training is still running.
    """
    output_dir = Path(output_dir)
    ranking_path = output_dir / "ranking.csv"
    if not ranking_path.is_file():
        print(f"Comparison not available yet: {ranking_path}. Finish the sweep first.")
        return None
    rows = read_rows(ranking_path)
    if not rows:
        print(f"Comparison not available yet: {ranking_path} contains no results.")
        return None
    for row in rows:
        for name in ("dropout", "l2", "dev_bce_mean", "dev_bce_std", "baseline_dev_bce_mean"):
            row[name] = float(row[name])
            if not math.isfinite(row[name]):
                raise ValueError(f"Nonfinite {name} in {ranking_path}")
        row["runs"] = int(row["runs"])
        if (not 0 <= row["dropout"] < 1 or row["l2"] <= 0 or row["dev_bce_std"] < 0
                or row["dev_bce_mean"] < 0 or row["runs"] < 1):
            raise ValueError(f"Invalid comparison values in {ranking_path}")
    if len({(r["dropout"], r["l2"]) for r in rows}) != len(rows):
        raise ValueError("Comparison requires one ranking row per dropout/L2 pair")
    dropouts = sorted({r["dropout"] for r in rows})
    l2_values = sorted({r["l2"] for r in rows})
    baseline = statistics.mean(r["baseline_dev_bce_mean"] for r in rows)
    run_counts = {r["runs"] for r in rows}
    run_label = f"{next(iter(run_counts))} matching random splits" if len(run_counts) == 1 else "matching random splits"
    best = min(rows, key=lambda r: (r["dev_bce_mean"], r["configuration"]))

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_unfiltered_bce_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9")
    markers = ("o", "s", "^")
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 12, "savefig.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(8.6, 5.5))
        for i, dropout in enumerate(dropouts):
            group = sorted((r for r in rows if r["dropout"] == dropout), key=lambda r: r["l2"])
            ax.errorbar([r["l2"] for r in group], [r["dev_bce_mean"] for r in group],
                        yerr=[r["dev_bce_std"] for r in group], label=f"Dropout {dropout:g}",
                        color=colors[i % len(colors)], marker=markers[i % len(markers)],
                        markersize=7, linewidth=1.9, capsize=4, capthick=1.3, elinewidth=1.3)
        ax.axhline(baseline, color="#666666", linewidth=1.4, linestyle=(0, (5, 3)),
                   label=f"Train-prior baseline ({baseline:.5f})")
        ax.scatter([best["l2"]], [best["dev_bce_mean"]], s=165, facecolors="none",
                   edgecolors="#222222", linewidths=1.4, zorder=5,
                   label=f"Selected: {best['configuration']}")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(l2_values))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set(xlabel="L2 coefficient (log scale)", ylabel="Development BCE — lower is better")
        ax.set_title("No-context stint MLP: dropout and L2", fontsize=15, fontweight="bold", pad=35)
        ax.text(.5, 1.025, f"Means ± sample SD across {run_label}; all stints included",
                ha="center", transform=ax.transAxes, fontsize=10, color="#444444")
        ax.grid(axis="y", alpha=.2, linewidth=.8)
        ax.margins(x=.12, y=.15)
        ax.legend(loc="best", framealpha=.95, fontsize=10)
        fig.tight_layout()
        destination = Path(destination) if destination else output_dir / "comparison.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200)
        plt.close(fig)
    print(f"Saved development comparison: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--destination", type=Path, help="Defaults to OUTPUT_DIR/comparison.png")
    args = parser.parse_args()
    comparison(args.output_dir, args.destination)


if __name__ == "__main__":
    main()
