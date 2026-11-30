"""Plot reliability from the saved final-report evaluation predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

PREDICTIONS = (Path(__file__).resolve().parents[3] /
               "experiments/whole_game_capacity/artifacts/report_evaluation_full_history/predictions.parquet")
BINS = np.linspace(0, 1, 6)
STYLES = {"Ridge": ("#a84820", "s"), "Hybrid": ("#08756d", "o")}


def draw_panel(ax, strip, title, predictions):
    data = {"Ridge": predictions.ridge_home_probability.to_numpy(),
            "Hybrid": predictions.five_home_probability.to_numpy(), "truth": predictions.actual_margin.gt(0).to_numpy()}
    ax.set_title(f"{title}  ·  {len(data['truth'])} games", fontsize=8.2, weight="bold")
    ax.plot([0, 1], [0, 1], color="#7e878b", ls=(0, (3.2, 2.5)), lw=.8)
    ax.set(xlim=(0, 1), ylim=(-.035, 1.035), xticks=BINS, yticks=BINS, xlabel="Mean predicted home-win probability")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", lw=.45, color="#e1e6e7")
    strip.set(xlim=(0, 1), ylim=(-.5, 1.5))
    strip.axis("off")
    for row, (name, (color, marker)) in enumerate(STYLES.items()):
        probability = data[name]
        groups = np.searchsorted(BINS[1:-1], probability, side="right")
        for group in range(len(BINS) - 1):
            select = groups == group
            count = select.sum()
            strip.text((BINS[group] + BINS[group + 1]) / 2, 1 - row, str(count),
                       ha="center", va="center", color=color, fontsize=7)
            if not count:
                continue
            mean = probability[select].mean()
            frequency = data["truth"][select].mean()
            # Wilson interval for the observed binary proportion, with the bin fixed.
            z = 1.96
            denominator = 1 + z**2 / count
            center = (frequency + z**2 / (2 * count)) / denominator
            radius = z * np.sqrt(frequency * (1 - frequency) / count + z**2 / (4 * count**2)) / denominator
            ax.vlines(mean, center - radius, center + radius, color=color, lw=1.05, alpha=.84)
            ax.scatter(mean, frequency, marker=marker, s=18, edgecolor=color,
                       facecolor=color if count >= 30 else "white", linewidth=.9, zorder=3)
            print(f"{title} {name} {BINS[group]:.1f}-{BINS[group+1]:.1f}: "
                  f"n={count}, mean p={mean:.3f}, observed={frequency:.3f}")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .55, "axes.edgecolor": "#a0abad",
                         "xtick.major.width": .5, "ytick.major.width": .5})
    predictions = pd.read_parquet(PREDICTIONS)
    opening = predictions.season.eq("2026-27")
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 2.92), gridspec_kw={"height_ratios": [7.1, 1]})
    fig.subplots_adjust(left=.13, right=.965, top=.87, bottom=.08, hspace=.66, wspace=.30)
    draw_panel(axes[0, 0], axes[1, 0], "Three late-season tests", predictions.loc[~opening])
    draw_panel(axes[0, 1], axes[1, 1], "2026–27 opening", predictions.loc[opening])
    axes[0, 0].set_ylabel("Observed home-win rate")
    for y, name in ((1, "Ridge"), (0, "Hybrid")):
        axes[1, 0].text(-.02, y, name, ha="right", va="center", color=STYLES[name][0], fontsize=7)
    fig.text(.55, .188, "Games per probability band", ha="center", color="#4d5c65", fontsize=7)
    handles = [Line2D([], [], marker=marker, ls="", color=color, ms=4.2, label=name)
               for name, (color, marker) in STYLES.items()]
    handles.append(Line2D([], [], color="#7e878b", ls="--", lw=.9, label="Perfect calibration"))
    fig.legend(handles=handles, loc="upper center", frameon=False, ncols=3,
               handlelength=1.4, columnspacing=1.4, borderaxespad=.1)
    fig.savefig(Path(__file__).with_name("calibration.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
