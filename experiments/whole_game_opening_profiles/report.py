"""Summarize matched opening-night profile experiments from saved logits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.whole_game_identity_ablation.report import (
    PROTOCOL_LABELS,
    SPLITS,
    _difference,
    _mean_sd,
    _plot_loss,
    _repeated_game_check,
    _summaries,
)
from experiments.whole_game_training_seasons.pooling_report import check_alignment, load_predictions
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals, read_json


LABELS = {
    "ridge": "Pregame ridge",
    "standalone": "Standalone projected co-play attention",
    "hybrid": "Frozen ridge + projected co-play attention",
}
ARMS = tuple(LABELS)
FITTED_ARMS = ARMS[1:]
PAIRS = (("standalone", "ridge"), ("hybrid", "ridge"), ("hybrid", "standalone"))


def _load_run(output, seed):
    folder = output / f"seed_{seed}"
    fit = read_json(folder / "fit.json")
    if fit["seed"] != seed or fit["test_used_during_training"] is not False:
        raise ValueError(f"Unexpected training configuration in {folder}")
    context, rows, metrics = {}, {}, {}
    for split in SPLITS:
        context[split], ridge_scores = load_predictions(folder, split, "ridge")
        scores = {"ridge": ridge_scores}
        for arm in FITTED_ARMS:
            candidate, scores[arm] = load_predictions(folder, split, arm)
            check_alignment(context[split], candidate, f"{folder}/{split}/{arm}")
        winners = context[split][2] > 0
        rows[split] = {
            arm: np.column_stack(((logits > 0) == winners, np.logaddexp(0., logits) - winners * logits))
            for arm, logits in scores.items()
        }
        metrics[split] = {
            arm: dict(zip(METRICS, values.mean(axis=0).tolist()))
            for arm, values in rows[split].items()
        }
    if any(np.intersect1d(a, b).size for a, b in zip(context["dev"][:2], context["test"][:2])):
        raise ValueError(f"Validation and test games overlap in {folder}")

    variants = {arm: fit["variants"][arm] for arm in FITTED_ARMS}
    for arm, variant in variants.items():
        history = variant["history"]
        epochs = [row["epoch"] for row in history]
        if (not epochs or epochs != sorted(set(epochs))
                or not all(np.isfinite(row[key]) for row in history
                           for key in ("train_log_loss", "dev_log_loss"))):
            raise ValueError(f"Invalid training loss history for {arm} in {folder}")
        best = min(history, key=lambda row: row["dev_log_loss"])
        if best["epoch"] != variant["best_epoch"] or not np.isclose(
            best["dev_log_loss"], metrics["dev"][arm]["log_loss"], atol=1e-7, rtol=1e-7,
        ):
            raise ValueError(f"Selected checkpoint disagrees with validation predictions for {arm} in {folder}")
    counts = {**fit.get("counts", {}), **{split: len(context[split][0]) for split in SPLITS}}
    run = dict(seed=seed, protocol=fit["protocol"], split_games=counts, variants=variants,
               coverage=fit.get("coverage", {}), **metrics)
    return run, context, rows


def _pair_test(game_ids, rows):
    paired = {}
    for candidate, reference in PAIRS:
        changes = np.concatenate([row["test"][candidate] - row["test"][reference] for row in rows])
        paired[f"{candidate}_vs_{reference}"] = dict(
            candidate=candidate, reference=reference,
            difference=dict(zip(METRICS, changes.mean(axis=0).tolist())),
            bootstrap=clustered_intervals(game_ids, changes),
        )
    return paired


def _data_rows(info, seeds):
    if all(str(seed) in info for seed in seeds):
        return [info[str(seed)] for seed in seeds]
    return [info]


def _range(counts):
    low, high = min(counts), max(counts)
    return f"{low:,}" if low == high else f"{low:,}–{high:,}"


def _profile_coverage(lines, data):
    rows = []
    for split, title in (("train", "Training"), ("dev", "Validation"), ("test", "Test")):
        stats = [row.get("profile_coverage", {}).get(split, {}) for row in data]
        slots = [row["slot_fraction"] for row in stats if "slot_fraction" in row]
        minutes = [row["minute_share_fraction"] for row in stats if "minute_share_fraction" in row]
        if slots and minutes:
            rows.append(f"| {title} | {np.mean(slots):.2%} | {np.mean(minutes):.2%} |")
    if rows:
        lines.extend([
            "", "## Previous-season profile coverage", "",
            "| Split | Active projected player slots with a profile | Projected minute share with a profile |",
            "| --- | ---: | ---: |", *rows,
        ])


def _markdown(report):
    protocol = report["protocol"]
    seeds = [run["seed"] for run in report["runs"]]
    summary = report["summary"]
    data = _data_rows(report["data"], seeds)
    lines = [
        "# Opening-night player profiles for whole-game forecasts", "",
        f"{PROTOCOL_LABELS[protocol]} evaluation with seeds {', '.join(map(str, seeds))} on "
        f"**{report['unique_test_games']:,} distinct test games**.", "",
        "Each player’s 507 features come from the previous regular season and stay fixed throughout "
        "the target season. Preprocessing is fitted on training games. A missing-profile flag "
        "accompanies the training-derived fallback. Projected rosters and minutes use strictly earlier "
        "game dates. Projected teammate overlap comes from earlier rotations, and opponent overlap "
        "uses the teams’ projected minutes.", "",
    ]
    if protocol == "chronological":
        lines.extend(["The chronological split is the primary forecasting comparison.", ""])
    else:
        lines.extend([
            "The shuffled split is an architecture comparison. Its training partition can contain "
            "games dated after held-out games.", "",
        ])
    counts = [run["split_games"] for run in report["runs"]]
    for key, title in (("train", "Training"), ("dev", "Validation"), ("test", "Test")):
        if all(key in row for row in counts):
            lines.append(f"- {title} games per seed — {_range([row[key] for row in counts])}")
    lines.extend([
        "",
        "| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS:
        dev, test = (summary[split][arm] for split in SPLITS)
        lines.append(f"| {LABELS[arm]} | {_mean_sd(dev['accuracy'], percent=True)} | "
                     f"{_mean_sd(dev['log_loss'])} | {_mean_sd(test['accuracy'], percent=True)} | "
                     f"{_mean_sd(test['log_loss'])} |")
    lines.extend([
        "", f"Validation log loss favors **{LABELS[report['selected_by_dev']]}**. "
        "Values are means and sample standard deviations across seeds.", "",
        "## Paired changes on the test games", "",
        "Each difference subtracts the second model from the first. The 95% confidence intervals "
        "resample whole games with the fitted models fixed. Repeated test appearances across seeds "
        "are resampled together.", "",
        "| Comparison | Change in accuracy (percentage points) | Change in log loss |",
        "| --- | ---: | ---: |",
    ])
    for pair in report["paired_test"].values():
        first, second = LABELS[pair["candidate"]], LABELS[pair["reference"]]
        lines.append(f"| {first} vs {second} | {_difference(pair, 'accuracy', 100, 2)} | "
                     f"{_difference(pair, 'log_loss', 1, 4)} |")
    _profile_coverage(lines, data)
    lines.extend(["", f"[Training and validation loss by seed]({report['loss_plot']})"])
    return "\n".join(lines) + "\n"


def write_report(output, seeds, *, info):
    """Write one protocol's metrics, matched bootstrap intervals and loss curves."""
    output, seeds = Path(output), tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require distinct seeds")
    runs, contexts, rows = zip(*(_load_run(output, seed) for seed in seeds))
    protocol = runs[0]["protocol"]
    if protocol not in PROTOCOL_LABELS or any(run["protocol"] != protocol for run in runs):
        raise ValueError("Require one supported split protocol")
    if protocol == "chronological":
        for context in contexts[1:]:
            for split in SPLITS:
                check_alignment(contexts[0][split], context[split], f"fixed chronological {split} split")
    _repeated_game_check([context[split] for context in contexts for split in SPLITS])
    game_ids = np.concatenate([context["test"][0] for context in contexts])
    summary = _summaries(runs, ARMS)
    report = dict(
        protocol=protocol, data=info, runs=runs, summary=summary,
        selected_by_dev=min(ARMS, key=lambda arm: summary["dev"][arm]["log_loss"]["mean"]),
        unique_test_games=len(np.unique(game_ids)), test_predictions=len(game_ids),
        paired_test=_pair_test(game_ids, rows), loss_plot=_plot_loss(output, runs, FITTED_ARMS, LABELS),
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(_markdown(report))
    return report
