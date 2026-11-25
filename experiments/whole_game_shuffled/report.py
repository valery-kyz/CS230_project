"""Report the measured whole-game shuffle comparison without fitting models."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parents[1]
DEFAULT_OUTPUT = ROOT / "outputs"
ORDER = ("ridge", "logistic", "mean_pool", "cross_minutes", "set_fixed_minutes", "cross_coplay")
SHORT_LABELS = {
    "ridge": "Linear ridge", "logistic": "Linear logistic", "mean_pool": "Pooled MLP",
    "cross_minutes": "Self/cross attention: minutes", "set_fixed_minutes": "Set attention: fixed minutes",
    "cross_coplay": "Self/cross attention: observed overlap",
}
METRICS = ("accuracy", "log_loss", "brier_score", "rmse")


def read(path):
    return json.loads(Path(path).read_text())


def chronological_results():
    """Read the corresponding existing results; do not re-evaluate old models."""
    folder = REPOSITORY_ROOT / "whole_game/models/outputs"
    probability = read(folder / "probability_check/comparison.json")
    fixed = read(folder / "set_attention_minutes_check/comparison.json")
    holdout = read(folder / "heldout_test_check/comparison.json")
    result = {}
    for group in probability["groups"]:
        if group["method"] != "bce":
            continue
        means, deviations = {}, {}
        for split, metrics in group["splits"].items():
            for metric in METRICS:
                if metric in metrics:
                    means[f"{split}_{metric}"] = metrics[metric]["mean"]
                    deviations[f"{split}_{metric}"] = metrics[metric]["sample_sd"]
        result[group["variant"]] = dict(variant=group["variant"], means=means, sample_sd=deviations)
    group = next(g for g in fixed["groups"] if g["method"] == "fixed_minutes")
    result["set_fixed_minutes"] = dict(variant="set_fixed_minutes", means={}, sample_sd={})
    for split, metrics in group["splits"].items():
        for metric in METRICS:
            if metric in metrics:
                result["set_fixed_minutes"]["means"][f"{split}_{metric}"] = metrics[metric]["mean"]
                result["set_fixed_minutes"]["sample_sd"][f"{split}_{metric}"] = metrics[metric]["sample_sd"]
    result["ridge"] = dict(variant="ridge", means={}, sample_sd={})
    for split in ("dev", "test"):
        for metric in METRICS:
            value = holdout["baselines"][split]["ridge"].get(metric)
            if value is not None:
                result["ridge"]["means"][f"{split}_{metric}"] = value
                result["ridge"]["sample_sd"][f"{split}_{metric}"] = 0.
    return result


def _number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def _percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def _mean_sd(group, field, *, percentage=False):
    mean = group["means"].get(field)
    if mean is None:
        return "—"
    deviation = group.get("sample_sd", {}).get(field)
    if percentage:
        return _percent(mean) + (f" ± {100 * deviation:.2f} pp" if deviation is not None else "")
    return f"{mean:.6f}" + (f" ± {deviation:.6f}" if deviation is not None else "")


def _validate(summary):
    groups = summary.get("groups", [])
    if len(groups) != len({g["variant"] for g in groups}) or not groups:
        raise ValueError("Require distinct measured model groups")
    if len(summary.get("seeds", [])) < 2:
        raise ValueError("A split comparison requires at least two seeds")
    for group in groups:
        for split in ("dev", "test"):
            value = group["means"].get(f"{split}_accuracy")
            if value is None or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("All model groups require measured dev/test accuracy")
        for metric, value in group["means"].items():
            if value is not None and not np.isfinite(value):
                raise ValueError(f"Nonfinite measured mean: {group['variant']} {metric}")
        for metric, value in group.get("sample_sd", {}).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"Invalid sample SD: {group['variant']} {metric}")
    return sorted(groups, key=lambda g: ORDER.index(g["variant"]) if g["variant"] in ORDER else len(ORDER))


def _margin_mix(margins):
    values = np.asarray(margins, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values == 0):
        raise ValueError("Outcome-mix summaries require finite decisive game margins")
    return dict(games=len(values), home_win_fraction=float(np.mean(values > 0)),
                close_game_fraction=float(np.mean(np.abs(values) <= 5)),
                mean_absolute_final_margin=float(np.mean(np.abs(values))))


def outcome_mix(summary):
    """Describe final-outcome distributions using saved targets only."""
    source = REPOSITORY_ROOT / "whole_game/data_engineering/outputs/training_coplay/chronological"
    rows = []
    for split in ("dev", "test"):
        with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
            mix = _margin_mix(archive["score"])
        rows.append(dict(strategy="Chronological", split=split, **mix))
    for split in ("dev", "test"):
        mixtures = []
        for seed in summary["seeds"]:
            candidates = [row for row in summary["per_run"] if row["seed"] == seed]
            if not candidates:
                raise ValueError("Outcome mix requires saved predictions for every split seed")
            path = Path(candidates[0]["directory"]) / f"{split}_predictions.npz"
            with np.load(path, allow_pickle=False) as archive:
                mixtures.append(_margin_mix(archive["target_margin"]))
        if len({mix["games"] for mix in mixtures}) != 1:
            raise ValueError("All shuffled seeds must preserve the same partition sizes")
        rows.append(dict(strategy="Shuffled (seed mean)", split=split,
            games=mixtures[0]["games"],
            **{field: float(np.mean([mix[field] for mix in mixtures]))
               for field in ("home_win_fraction", "close_game_fraction", "mean_absolute_final_margin")}))
    return rows


def _csv(output, groups, chronological):
    fields = ["variant", "model", "parameters"]
    fields += [f"{split}_{metric}_{suffix}" for split in ("train", "dev", "test")
               for metric in METRICS for suffix in ("mean", "sample_sd")]
    fields += [f"chronological_{split}_{metric}" for split in ("dev", "test") for metric in METRICS]
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in groups:
            row = dict(variant=group["variant"], model=group.get("label", SHORT_LABELS.get(group["variant"], group["variant"])),
                       parameters=group.get("parameters"))
            for split in ("train", "dev", "test"):
                for metric in METRICS:
                    field = f"{split}_{metric}"
                    row[f"{field}_mean"] = group["means"].get(field)
                    row[f"{field}_sample_sd"] = group.get("sample_sd", {}).get(field)
            previous = chronological.get(group["variant"], {}).get("means", {})
            row.update({f"chronological_{split}_{metric}": previous.get(f"{split}_{metric}")
                        for split in ("dev", "test") for metric in METRICS})
            writer.writerow(row)


def _plot(output, groups, chronological):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_shuffled_matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/whole_game_shuffled_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.7), sharey=True)
        for ax, metric, title, factor in zip(axes, ("accuracy", "log_loss"),
                ("Test winner accuracy (%) ↑", "Test BCE / log loss ↓"), (100., 1.)):
            for index, group in enumerate(groups):
                field = f"test_{metric}"
                value = group["means"].get(field)
                if value is not None:
                    deviation = group.get("sample_sd", {}).get(field)
                    ax.errorbar(factor * value, index - .09,
                        xerr=factor * deviation if deviation is not None else None,
                        color="#0072B2", marker="o", capsize=4, markersize=6,
                        linestyle="none", label="Random splits (mean ± SD)" if index == 0 or (metric == "log_loss" and index == 1) else None)
                old = chronological.get(group["variant"], {}).get("means", {}).get(field)
                if old is not None:
                    ax.plot(factor * old, index + .09, color="#D55E00", marker="D", markersize=5,
                        linestyle="none", label="Saved chronological split" if index == 0 or (metric == "log_loss" and index == 2) else None)
            ax.set_xlabel(title)
            ax.grid(axis="x", alpha=.2)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(axis="x", useOffset=False)
            ax.margins(x=.14)
        axes[0].set_yticks(np.arange(len(groups)), [SHORT_LABELS.get(g["variant"], g.get("label", g["variant"])) for g in groups])
        axes[0].invert_yaxis()
        axes[0].legend(loc="best", fontsize=9)
        fig.suptitle("Whole-game models after shuffling game assignments", fontsize=15, fontweight="bold", y=.985)
        fig.text(.5, .915, "Same retained game cohort and split sizes; test membership differs. Random error bars are sample SD across split seeds.",
                 ha="center", color="#444444", fontsize=10)
        fig.text(.5, .025, "Retrospective season-end profiles and actual minutes / overlap. Ridge predicts margins and has no BCE score.",
                 ha="center", color="#555555", fontsize=9)
        fig.tight_layout(rect=(0, .065, 1, .88), w_pad=3.)
        fig.savefig(output / "comparison.png", dpi=180)
        plt.close(fig)


def write_report(output_dir=DEFAULT_OUTPUT):
    """Create report and plot from final saved metrics; never train or infer."""
    output = Path(output_dir)
    summary = read(output / "summary.json")
    groups = _validate(summary)
    chronological = {g["variant"]: g for g in summary.get("chronological", [])} if summary.get("chronological") else chronological_results()
    counts = summary.get("split_counts", {"train": 2743, "dev": 582, "test": 589})
    seeds = summary["seeds"]
    settings = summary.get("settings", {})
    lines = ["# Shuffled whole-game comparison", "",
        f"Random whole-game assignments use split seeds {', '.join(map(str, seeds))}. The same retained "
        f"{sum(counts.values()):,} games are used, with {counts['train']:,} train / {counts['dev']:,} dev / {counts['test']:,} test games per split. "
        "Games remain intact; player rows, individual minute shares and observed overlap matrices stay aligned.", "",
        "Player features are rebuilt from raw cleaned profiles for each split. Original whole-game 0.5th/99.5th percentile "
        "clipping, imputation and normalization are fitted only on unique profiles appearing in that split's training games, "
        "then frozen for dev/test. All 507 ordered features and the original retained cohort are preserved.", "",
        "## Measured random-split performance", "",
        "Arithmetic means ± sample standard deviations across the split seeds. Neural model initialization uses the matching seed, "
        "so this variation combines different game assignments and initializations; it is not a confidence interval. "
        "All final games are decisive, and each game receives equal evaluation weight.", "",
        "| Model | Parameters | Dev accuracy | Test accuracy | Test BCE ↓ | Test Brier ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        label = group.get("label", SHORT_LABELS.get(group["variant"], group["variant"]))
        parameters = group.get("parameters")
        lines.append(f"| {label} | {parameters:,} | {_mean_sd(group, 'dev_accuracy', percentage=True)} | "
                     f"{_mean_sd(group, 'test_accuracy', percentage=True)} | {_mean_sd(group, 'test_log_loss')} | "
                     f"{_mean_sd(group, 'test_brier_score')} |" if parameters is not None else
                     f"| {label} | — | {_mean_sd(group, 'dev_accuracy', percentage=True)} | {_mean_sd(group, 'test_accuracy', percentage=True)} | "
                     f"{_mean_sd(group, 'test_log_loss')} | {_mean_sd(group, 'test_brier_score')} |")
    ridge = next((g for g in groups if g["variant"] == "ridge"), None)
    if ridge is not None:
        lines += ["", "Ridge is an additive linear **point-margin** model with a training-fitted intercept and penalty 0.1; "
                  "winner predictions use the sign of the margin. It has no fitted probability map, so BCE and Brier are omitted. "
                  f"Its random-split test RMSE is **{_mean_sd(ridge, 'test_rmse')} points**. "
                  "The separate logistic baseline is linear and additive on the home-win logit. Its training-only objective is "
                  "`BCE + 0.5 × 0.001 × sum(coefficients²)`, with an unpenalized bias. It uses full-batch float64 L-BFGS "
                  "with at most 500 iterations and a checked maximum absolute objective gradient of at most 1e-5."]
    logistic = next((g for g in groups if g["variant"] == "logistic"), None)
    if logistic is not None:
        reference = logistic["means"]
        lines += ["", "## Paired differences from the linear BCE baseline", "",
            "Each difference compares models evaluated on identical games within each new split. "
            "Reported gains are averages over the same split seeds, without treating overlapping random partitions as independent evidence.", "",
            "| Model | Test accuracy gain (pp) ↑ | Test BCE reduction ↑ | Test Brier reduction ↑ |",
            "| --- | ---: | ---: | ---: |"]
        for group in groups:
            if group["variant"] in {"ridge", "logistic"}:
                continue
            means = group["means"]
            accuracy = 100 * (means["test_accuracy"] - reference["test_accuracy"])
            bce = reference["test_log_loss"] - means["test_log_loss"] if means.get("test_log_loss") is not None else None
            brier = reference["test_brier_score"] - means["test_brier_score"] if means.get("test_brier_score") is not None else None
            label = group.get("label", SHORT_LABELS.get(group["variant"], group["variant"]))
            lines.append(f"| {label} | {accuracy:+.2f} | {bce:+.6f} | {brier:+.6f} |" if bce is not None and brier is not None else
                         f"| {label} | {accuracy:+.2f} | {_number(bce)} | {_number(brier)} |")
    lines += ["", "## Saved chronological versus shuffled assignments", "",
        "The chronological reference uses one fixed set of game assignments with three model initializations. "
        "The random experiment uses three different game assignments and corresponding initializations. "
        "Their test game mixes differ, so this table describes performance under the two split strategies; "
        "it is not a paired comparison on identical test examples.", "",
        "| Model | Chronological dev accuracy | Shuffled dev accuracy | Chronological test accuracy | Shuffled test accuracy | Chronological test BCE | Shuffled test BCE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        previous = chronological.get(group["variant"], {}).get("means", {})
        current = group["means"]
        label = group.get("label", SHORT_LABELS.get(group["variant"], group["variant"]))
        lines.append(f"| {label} | {_percent(previous.get('dev_accuracy'))} | {_percent(current.get('dev_accuracy'))} | "
                     f"{_percent(previous.get('test_accuracy'))} | {_percent(current.get('test_accuracy'))} | "
                     f"{_number(previous.get('test_log_loss'))} | {_number(current.get('test_log_loss'))} |")
    if summary.get("per_run"):
        lines += ["", "## Outcome mix across partitions", "",
            "These descriptive statistics use final margins from the chronological dataset and saved shuffled prediction targets; "
            "no models are fitted or evaluated to produce them. A close game has an absolute final margin of at most five points. "
            "Shuffled rows average the three partition-level statistics, with the shown number of games in each seed's partition.", "",
            "| Assignment | Partition | Games per partition | Home-win fraction | Close-game fraction (≤5 points) | Mean absolute final margin (points) |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
        for row in outcome_mix(summary):
            lines.append(f"| {row['strategy']} | {row['split']} | {row['games']:,} | "
                         f"{_percent(row['home_win_fraction'])} | {_percent(row['close_game_fraction'])} | "
                         f"{row['mean_absolute_final_margin']:.2f} |")
        lines += ["", "Different test outcome mixes can change winner accuracy independently of model quality. "
            "In particular, a partition containing more large-margin games may be easier to classify. "
            "The chronological-to-shuffled accuracy change therefore does not isolate the effect of the split strategy on generalization."]
    lines += ["", "## Controls and interpretation", "",
        f"Neural fits keep the existing architectures and BCE settings: Adam at {settings.get('learning_rate', .001)}, "
        f"batch {settings.get('batch_size', 64)}, up to {settings.get('epochs', 150)} epochs, "
        f"patience {settings.get('patience', 20)} and min_delta {settings.get('min_delta', .0001)}. "
        "Player/scorer dropout remains 0.25 and attention dropout 0.1. Checkpoints select by lowest dev BCE. "
        "All selected fits and training-fitted baselines are locked before test inference; no test fitting, calibration or threshold tuning is performed.", "",
        "The baseline and minute-only models receive player profiles and actual individual minutes. "
        "Observed co-play attention additionally receives measured teammate/opponent overlap, so its advantage can reflect extra information as well as architecture. "
        "Random partitions mix seasons and dates across training and evaluation and often share player-season profiles. "
        "Preprocessing statistics use only profiles appearing in training games; profiles can appear in both train and held-out games. "
        "This does not make the underlying final-season statistics available before each game.", "",
        "All results remain **retrospective**, using same-season final player profiles and actual minutes/overlap. "
        "A different score after shuffling does not establish pregame generalization, causal player synergy or a single explanation for the chronological/random gap. "
        "Existing chronological results are preserved. The random test sets include games previously inspected in the project, so this is a diagnostic comparison.", "",
        "## Per-run checkpoints", "",
        "| Model | Split/init seed | Selected epoch | Completed epochs | Dev BCE | Test accuracy | Test BCE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.get("per_run", []):
        splits = row.get("splits", {})
        selected_epoch = row.get("best_epoch")
        completed_epochs = row.get("epochs_completed")
        lines.append(f"| {SHORT_LABELS.get(row['variant'], row['variant'])} | {row['seed']} | "
                     f"{selected_epoch if selected_epoch is not None else '—'} | {completed_epochs if completed_epochs is not None else '—'} | "
                     f"{_number(splits.get('dev', {}).get('log_loss'))} | {_percent(splits.get('test', {}).get('accuracy'))} | "
                     f"{_number(splits.get('test', {}).get('log_loss'))} |")
    lines += ["", "![Whole-game split comparison](comparison.png)", "",
        "Machine-readable means and sample SD: [comparison.csv](comparison.csv). "
        "All detailed scores: [summary.json](summary.json).", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))
    _csv(output, groups, chronological)
    _plot(output, groups, chronological)
    return output / "RESULTS.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(write_report(args.output_dir))


if __name__ == "__main__":
    main()
