"""Plot the paired no-context attention mean/PMA experiment after evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
VARIANTS = ("mean", "pma")
SEEDS = (42, 43, 44)


def read_json(path):
    return json.loads(Path(path).read_text())


def load_runs(output):
    """Require all six fixed runs and both predefined test evaluations."""
    runs = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            directory = Path(output) / variant / f"seed_{seed}"
            paths = [directory / name for name in ("config.json", "metrics.json", "test_metrics.json")]
            if not all(path.is_file() for path in paths):
                return None
            config, fit, test = [read_json(path) for path in paths]
            runs[(variant, seed)] = dict(input_sha256=config["input_sha256"],
                                        dev=fit["dev"]["model"], test=test["model"])
    for seed in SEEDS:
        if runs[("mean", seed)]["input_sha256"] != runs[("pma", seed)]["input_sha256"]:
            raise ValueError("Paired attention variants use different prepared inputs")
    return runs


def references(output, runs):
    """Read old references only when all their input hashes match paired runs."""
    parent = Path(output).parent
    locations = []
    selection_path = parent / "selection.json"
    if selection_path.exists():
        selected = read_json(selection_path)["selected_configuration"]
        locations.append(("Existing MLP", parent / selected))
    locations.append(("Linear baseline", parent / "linear_baseline"))
    result = []
    for name, location in locations:
        scores, matches = [], True
        for seed in SEEDS:
            directory = location / f"seed_{seed}"
            paths = [directory / filename for filename in ("config.json", "metrics.json", "test_metrics.json")]
            if not all(path.is_file() for path in paths):
                matches = False
                break
            config, fit, test = [read_json(path) for path in paths]
            if config["input_sha256"] != runs[("mean", seed)]["input_sha256"]:
                matches = False
                break
            scores.append(dict(dev=fit["dev"]["model"], test=test["model"]))
        if matches:
            result.append(dict(name=name, **{split: {
                metric: statistics.mean(score[split][metric] for score in scores)
                for metric in ("bce", "decisive_accuracy")}
                for split in ("dev", "test")}))
    return result


def comparison(output_dir=ROOT / "outputs/attention_pooling", destination=None):
    output = Path(output_dir)
    runs = load_runs(output)
    if runs is None:
        print("Attention comparison is not ready: all six fits and test evaluations are required.")
        return None
    reference = references(output, runs)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_unfiltered_bce_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#0072B2", "#D55E00", "#009E73")
    reference_colors = ("#8E63A5", "#666666")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.3))
        for row, split in enumerate(("dev", "test")):
            for column, metric in enumerate(("bce", "decisive_accuracy")):
                ax = axes[row, column]
                factor = 100. if metric == "decisive_accuracy" else 1.
                for color, seed in zip(colors, SEEDS):
                    values = [factor*runs[(variant, seed)][split][metric] for variant in VARIANTS]
                    ax.plot([0, 1], values, color=color, alpha=.75, marker="o", linewidth=1.3,
                            markersize=5, label=f"Seed {seed}")
                samples = [[factor*runs[(variant, seed)][split][metric] for seed in SEEDS]
                           for variant in VARIANTS]
                ax.errorbar([0, 1], [statistics.mean(s) for s in samples],
                            yerr=[statistics.stdev(s) for s in samples], color="#111111",
                            marker="D", linestyle="none", markersize=6, capsize=5,
                            elinewidth=1.5, label="Mean ± sample SD", zorder=5)
                for index, previous in enumerate(reference):
                    ax.axhline(factor*previous[split][metric], color=reference_colors[index % 2],
                               linestyle=(0, (4, 3)), linewidth=1.2, label=f"{previous['name']} mean")
                ax.set_xticks([0, 1], ["Attention + mean", "Attention + PMA (4)"])
                ax.set_xlim(-.3, 1.3)
                ax.set_ylabel("BCE — lower is better" if metric == "bce"
                              else "Decisive accuracy (%) — higher is better")
                ax.set_title(("Development" if split == "dev" else "Test") +
                             (" BCE" if metric == "bce" else " accuracy"), fontweight="bold")
                ax.grid(axis="y", alpha=.2)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                ax.margins(y=.15)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .012),
                   ncol=3, frameon=False, fontsize=9)
        fig.suptitle("No-context attention: mean pooling versus four-query PMA", fontsize=15,
                     fontweight="bold", y=.985)
        fig.text(.5, .952, "Three matching random splits; bars show sample SD, not confidence intervals",
                 ha="center", color="#444444", fontsize=10)
        fig.tight_layout(rect=(0, .09, 1, .93), h_pad=2.0, w_pad=2.0)
        destination = Path(destination) if destination else output / "comparison.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200)
        plt.close(fig)
    print(f"Saved attention comparison: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/attention_pooling")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    comparison(args.output_dir, args.destination)


if __name__ == "__main__":
    main()
