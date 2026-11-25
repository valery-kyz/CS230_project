"""Compare overlap-aware ridge models with the saved whole-game references."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .baseline_report import ARM_LABELS, baseline_folders
from .pooling_report import MARGIN_TOLERANCE, PARTITIONS, check_alignment, load_predictions
from .report import ARMS, DEFAULT_OUTPUT, SEEDS, SPLITS, clustered_intervals, read_json


MODELS = {
    "ridge": "Original linear ridge",
    "ridge_tuned": "Linear ridge with validation-selected penalty",
    "ridge_minutes_pairs": "Ridge with pair features from total minutes",
    "ridge_overlap_pairs": "Ridge with pair features from actual overlap",
    "cross_coplay": "Actual-overlap attention",
}
METRICS = ("accuracy", "accuracy_with_near_misses", "margin_mae")


def score_predictions(validation_scores, validation_margins, test_scores, test_margins):
    squared_size = np.dot(validation_scores, validation_scores)
    if squared_size <= 0:
        raise ValueError("Validation predictions must contain a nonzero score")
    scale = np.dot(validation_scores, validation_margins) / squared_size
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive validation-fitted margin scale")
    correct = (test_scores > 0) == (test_margins > 0)
    abs_error = np.abs(scale * test_scores - test_margins)
    columns = np.column_stack((correct, correct | (abs_error <= MARGIN_TOLERANCE), abs_error))
    return float(scale), columns


def compare_seed(output, reference, seed):
    predictions = {}
    details = {}
    expected = None
    for arm in ARMS:
        relative = Path(arm) / f"seed_{seed}"
        folders = {
            "ridge": baseline_folders(reference / "baselines", arm, seed)["ridge"],
            "ridge_tuned": output / relative / "ridge_tuned",
            "ridge_minutes_pairs": output / relative / "ridge_minutes_pairs",
            "ridge_overlap_pairs": output / relative / "ridge_overlap_pairs",
            "cross_coplay": reference / relative,
        }
        attention = {split: load_predictions(folders["cross_coplay"], split, "logits") for split in PARTITIONS}
        context = {split: attention[split][0] for split in PARTITIONS}
        for left, right in combinations(PARTITIONS, 2):
            if any(np.intersect1d(a, b).size for a, b in zip(context[left][:2], context[right][:2])):
                raise ValueError(f"Overlapping {left} and {right} games for {arm}, seed {seed}")
        if expected is None:
            expected = context
        for split in SPLITS:
            check_alignment(expected[split], context[split], f"{arm}, seed {seed}, {split}")
        predictions[arm] = {}
        details[arm] = {}
        data_dir = Path(read_json(folders["cross_coplay"] / "config.json")["data_dir"]).resolve()
        for model, folder in folders.items():
            config = read_json(folder / "config.json")
            if (config["variant"] != model or config["seed"] != seed
                    or config.get("test_used_during_training") or config.get("smoke_test_only")
                    or config.get("training_seasons", arm) != arm
                    or Path(config["data_dir"]).resolve() != data_dir):
                raise ValueError(f"Unexpected model or data configuration in {folder}")
            scores = {}
            for split in PARTITIONS:
                observed, values = (attention[split] if model == "cross_coplay"
                                    else load_predictions(folder, split, "margin"))
                check_alignment(context[split], observed, f"{folder}/{split}")
                scores[split] = values
            scale, per_game = score_predictions(scores["dev"], context["dev"][2], scores["test"],
                                                context["test"][2])
            predictions[arm][model] = per_game
            details[arm][model] = dict(zip(METRICS, per_game.mean(axis=0).tolist()),
                                       games=len(per_game), margin_scale=scale, penalty=config.get("penalty"))
    return details, predictions, expected["test"][0]


def paired_intervals(ids, first, second):
    delta = first[:, :2] - second[:, :2]
    bootstrap = clustered_intervals(ids, delta)
    bootstrap["intervals"] = dict(zip(METRICS[:2], bootstrap["intervals"].values()))
    return dict(zip(METRICS[:2], delta.mean(axis=0).tolist()), bootstrap=bootstrap)


def render_markdown(result):
    lines = [
        "# Whole-game ridge with teammate and opponent overlap", "",
        f"Each model makes {result['test_predictions']:,} test predictions per training window "
        f"on the same {result['unique_test_games']:,} distinct games. These are retrospective evaluations "
        "using season-end player profiles and actual game minutes.", "",
        "The new ridge fits select their regularization penalty by validation margin error. "
        "The pair-feature fits add teammate and opponent interactions between 16 player-profile "
        "components learned on training games. Pair weights use either actual seconds shared or "
        "weights derived from total minutes. Winner accuracy uses the sign of the score. A wrong winner "
        f"receives near-miss credit when the margin error is at most {MARGIN_TOLERANCE} points. "
        "Margin errors use a positive scale fitted on validation games only.", "",
        "| Training window | Model | Winner accuracy | With near misses | Mean absolute margin error |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm, models in result["pooled_test"].items():
        for key, values in models.items():
            lines.append(
                f"| {ARM_LABELS[arm]} | {MODELS[key]} | {values['accuracy']:.2%} | "
                f"{values['accuracy_with_near_misses']:.2%} | {values['margin_mae']:.2f} points |"
            )
    lines.extend([
        "", "Intervals resample whole games with the fitted models held fixed. Differences are "
        "actual-overlap ridge minus the comparison model, in percentage points.", "",
        "| Training window | Compared with | Winner accuracy change (95% interval) | With near misses (95% interval) |",
        "| --- | --- | ---: | ---: |",
    ])
    for arm, comparisons in result["paired_test"].items():
        for key, values in comparisons.items():
            bounds = values["bootstrap"]["intervals"]
            formatted = []
            for metric in METRICS[:2]:
                low, high = (100 * x for x in bounds[metric])
                formatted.append(f"{100 * values[metric]:+.2f} [{low:+.2f}, {high:+.2f}]")
            lines.append(f"| {ARM_LABELS[arm]} | {MODELS[key]} | {formatted[0]} | {formatted[1]} |")
    return "\n".join(lines) + "\n"


def write_report(output_dir, reference_dir=DEFAULT_OUTPUT):
    output, reference = Path(output_dir), Path(reference_dir)
    details, predictions, test_ids = zip(*(compare_seed(output, reference, seed) for seed in SEEDS))
    test_ids = np.concatenate(test_ids)
    pooled, paired = {}, {}
    for arm in ARMS:
        values = {key: np.concatenate([row[arm][key] for row in predictions]) for key in MODELS}
        pooled[arm] = {key: dict(zip(METRICS, rows.mean(axis=0).tolist())) for key, rows in values.items()}
        paired[arm] = {key: paired_intervals(test_ids, values["ridge_overlap_pairs"], values[key])
                       for key in ("ridge_minutes_pairs", "ridge_tuned", "ridge")}
    result = dict(seeds=SEEDS, test_predictions=len(test_ids), unique_test_games=len(np.unique(test_ids)),
                  near_miss_tolerance=MARGIN_TOLERANCE, pooled_test=pooled, paired_test=paired,
                  by_seed=dict(zip(SEEDS, details)))
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(render_markdown(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "ridge_overlap")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_OUTPUT)
    write_report(**vars(parser.parse_args()))
