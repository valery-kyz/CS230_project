"""Report matched ridge comparisons for minute- and overlap-weighted pairs."""

from pathlib import Path

import numpy as np

from experiments.whole_game_identity_ablation.report import (
    _difference,
    _mean_sd,
    _repeated_game_check,
)
from experiments.whole_game_training_seasons.pooling_report import (
    ALIGNMENT_FIELDS,
    check_alignment,
    load_predictions,
)
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals
from model.common import write_json


PROTOCOLS = ("chronological", "shuffled")
SPLITS = ("dev", "test")
CELLS = {
    "opening_actual": "Previous-season profiles",
    "final_actual": "Same-season profiles",
}
MODELS = {
    "ridge": "Plain ridge",
    "ridge_minutes_pairs": "Ridge + total-minute pairs",
    "ridge_overlap_pairs": "Ridge + actual-overlap pairs",
}
COMPARISONS = (
    ("ridge_minutes_pairs", "ridge"),
    ("ridge_overlap_pairs", "ridge"),
    ("ridge_overlap_pairs", "ridge_minutes_pairs"),
)


def read_run(folder, references):
    run = {}
    for split in SPLITS:
        rows, absolute_errors = {}, {}
        path = folder / f"{split}_predictions.npz"
        with np.load(path, allow_pickle=False) as archive:
            for arm in MODELS:
                context, logits = load_predictions(folder, split, arm)
                check_alignment(references.setdefault(split, context), context, f"{path}/{arm}")
                target = context[-1]
                winner = target > 0
                rows[arm] = np.column_stack((
                    (logits > 0) == winner,
                    np.logaddexp(0., np.where(winner, -logits, logits)),
                ))
                field = f"margin_{arm}"
                if field in archive:
                    margin = archive[field].astype(np.float64)
                    if margin.shape != target.shape or not np.isfinite(margin).all():
                        raise ValueError(f"Invalid point prediction at {path}/{field}")
                    absolute_errors[arm] = np.abs(margin - target)
        run[split] = (rows, absolute_errors)
    for field, validation, test in zip(ALIGNMENT_FIELDS[:2], references["dev"], references["test"]):
        if np.intersect1d(validation, test).size:
            raise ValueError(f"Validation and test overlap by {field} in {folder}")
    return run


def summarize(runs):
    summary = {}
    for split in SPLITS:
        summary[split] = {}
        for arm in MODELS:
            scores = [run[split][0][arm].mean(axis=0) for run in runs]
            summaries = dict(zip(METRICS, np.asarray(scores).T))
            if all(arm in run[split][1] for run in runs):
                summaries["margin_mae"] = np.asarray([run[split][1][arm].mean() for run in runs])
            summary[split][arm] = {
                name: dict(mean=float(values.mean()),
                           sd=float(values.std(ddof=1)) if len(values) > 1 else None)
                for name, values in summaries.items()
            }
    return summary


def estimate(game_ids, delta):
    return dict(
        difference=dict(zip(METRICS, delta.mean(axis=0).tolist())),
        bootstrap=clustered_intervals(game_ids, delta),
    )


def compare_test(game_ids, scores):
    model_comparisons = {}
    for cell, arms in scores.items():
        model_comparisons[cell] = {
            f"{candidate}_vs_{reference}": estimate(game_ids, arms[candidate] - arms[reference])
            for candidate, reference in COMPARISONS
        }
    profile_change = {
        arm: scores["opening_actual"][arm] - scores["final_actual"][arm]
        for arm in MODELS
    }
    return dict(
        model_comparisons=model_comparisons,
        profile_change={arm: estimate(game_ids, delta) for arm, delta in profile_change.items()},
        overlap_vs_ridge_profile_change=estimate(
            game_ids, profile_change["ridge_overlap_pairs"] - profile_change["ridge"]
        ),
    )


def score_protocol(folder, seeds, chronological):
    runs = {cell: [] for cell in CELLS}
    contexts = {split: [] for split in SPLITS}
    fixed = {}
    for seed in seeds:
        references = fixed if chronological else {}
        for cell in CELLS:
            runs[cell].append(read_run(folder / cell / f"seed_{seed}", references))
        for split in SPLITS:
            contexts[split].append(references[split])
    for collection in contexts.values():
        _repeated_game_check(collection)
    game_ids = np.concatenate([context[0] for context in contexts["test"]])
    scores = {
        cell: {arm: np.concatenate([run["test"][0][arm] for run in records])
               for arm in MODELS}
        for cell, records in runs.items()
    }
    return dict(
        unique_test_games=int(np.unique(game_ids).size),
        test_predictions=len(game_ids),
        summary={cell: summarize(records) for cell, records in runs.items()},
        paired_test=compare_test(game_ids, scores),
    )


def difference_columns(effect):
    return f"{_difference(effect, 'accuracy', 100, 2)} | {_difference(effect, 'log_loss', 1, 4)}"


def render_markdown(report):
    seed_text = ", ".join(map(str, report["seeds"]))
    lines = [
        "# Ridge with teammate and opponent overlap", "",
        "All models use matched games, actual minute weights and the same player profiles "
        f"within each condition. The comparison uses seeds {seed_text}. "
        "All variants fit the point margin with a ridge penalty of 0.1 and use the same "
        "five training folds to fit a positive scale for win logits.", "",
        "Pair interactions use 16 principal components fitted on training profiles. "
        "The teammate block uses distinct players, and the opponent block retains the direction "
        "of the matchup. The total-minute control weights pairs by the product of the two players’ "
        "observed minute shares. The overlap variant uses the seconds each pair actually "
        "shared the court.", "",
        "The reported 95% paired intervals resample whole games with fitted models held fixed "
        "and keep repeated predictions of the same game together across seeds.", "",
    ]
    for protocol, result in report["protocols"].items():
        summary = result["summary"]
        paired = result["paired_test"]
        heading = "Chronological" if protocol == "chronological" else "Shuffled whole games"
        mae = all("margin_mae" in summary[cell]["test"][arm] for cell in CELLS for arm in MODELS)
        lines.extend([
            f"## {heading}", "",
            f"The test set contains {result['unique_test_games']:,} distinct games. "
            "The table shows means and sample standard deviations across seeds.", "",
            "| Profiles | Model | Validation log loss | Test accuracy | Test log loss |"
            + (" Test margin MAE |" if mae else ""),
            "| --- | --- | ---: | ---: | ---: |" + (" ---: |" if mae else ""),
        ])
        for cell, label in CELLS.items():
            for arm, model in MODELS.items():
                dev, test = (summary[cell][split][arm] for split in SPLITS)
                row = (f"| {label} | {model} | {_mean_sd(dev['log_loss'])} | "
                       f"{_mean_sd(test['accuracy'], percent=True)} | {_mean_sd(test['log_loss'])} |")
                lines.append(row + (f" {_mean_sd(test['margin_mae'])} |" if mae else ""))
        lines.extend([
            "", "### Paired test comparisons", "",
            "| Profiles | Comparison | Accuracy change (pp) | Log-loss change |",
            "| --- | --- | ---: | ---: |",
        ])
        for cell, label in CELLS.items():
            for candidate, reference in COMPARISONS:
                estimate = paired["model_comparisons"][cell][f"{candidate}_vs_{reference}"]
                lines.append(f"| {label} | {MODELS[candidate]} vs {MODELS[reference]} | "
                             f"{difference_columns(estimate)} |")
        lines.extend([
            "", "### Changing to previous-season profiles", "",
            "The first three rows show the previous-season score minus the same-season score. "
            "The last row measures how much the change differs between actual-overlap ridge "
            "and plain ridge. Positive accuracy and negative log-loss differences favor "
            "actual-overlap ridge in that row.", "",
            "| Model or comparison | Accuracy change (pp) | Log-loss change |",
            "| --- | ---: | ---: |",
        ])
        for arm, label in MODELS.items():
            lines.append(f"| {label} | {difference_columns(paired['profile_change'][arm])} |")
        lines.append(
            f"| Profile change for actual-overlap ridge vs plain ridge | "
            f"{difference_columns(paired['overlap_vs_ridge_profile_change'])} |"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_report(output, seeds):
    """Write the aligned ridge comparisons to RESULTS.md and metrics.json."""
    output, seeds = Path(output), tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require distinct training seeds")
    report = dict(
        seeds=list(seeds),
        protocols={protocol: score_protocol(output / protocol, seeds, protocol == "chronological")
                   for protocol in PROTOCOLS},
    )
    write_json(output / "metrics.json", report)
    (output / "RESULTS.md").write_text(render_markdown(report))
    return report
