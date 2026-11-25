"""Evaluate whole-game attention on one strictly chronological split."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pooling_report import MARGIN_TOLERANCE, PARTITIONS, check_alignment, load_predictions
from .report import DEFAULT_OUTPUT, METRICS, clustered_intervals, read_json
from .ridge_overlap_report import score_predictions
from .ridge_residual_report import MODELS, ridge_logits, score_metrics


DEFAULT_DATA = DEFAULT_OUTPUT.parent / "data_historical"


def split_context(data_dir):
    manifest = read_json(data_dir / "split_manifest.json")
    context, dates, counts = {}, {}, {}
    for split in PARTITIONS:
        audit = pd.read_parquet(data_dir / f"{split}_audit.parquet")
        counts[split] = len(audit)
        if not len(audit) or not np.array_equal(audit.array_index, np.arange(len(audit))):
            raise ValueError(f"Expected populated and ordered {split} audit")
        game_dates = pd.to_datetime(audit.game_date)
        if game_dates.isna().any() or not game_dates.is_monotonic_increasing:
            raise ValueError(f"Invalid calendar order for {split}")
        dates[split] = {"min": game_dates.min().date().isoformat(), "max": game_dates.max().date().isoformat()}
        margins = (audit.home_points - audit.away_points).to_numpy()
        indices = np.load(data_dir / f"{split}_source_indices.npy", allow_pickle=False)
        np.testing.assert_array_equal(audit.source_cohort_index, indices, err_msg=f"Wrong source indices for {split}")
        context[split] = (audit.game_id.astype(str).to_numpy(), indices, margins)
    if counts != manifest["split_game_counts"] or dates != manifest["split_dates"]:
        raise ValueError("Prepared split counts or dates disagree with the manifest")
    for left, right in combinations(PARTITIONS, 2):
        if dates[left]["max"] >= dates[right]["min"]:
            raise ValueError(f"{left} and {right} dates must be strictly separated")
        if any(np.intersect1d(a, b).size for a, b in zip(context[left][:2], context[right][:2])):
            raise ValueError(f"Overlapping {left} and {right} games")
    return context, counts, dates


def compare_models(output, context):
    predictions = {}
    for model in MODELS:
        scores = {}
        for split in PARTITIONS:
            score_field = "margin" if model == "ridge" else "logits"
            observed, scores[split] = load_predictions(output / model, split, score_field)
            check_alignment(context[split], observed, f"{model}/{split}")
        predictions[model] = scores

    metrics, outcomes = {}, {}
    for model, scores in predictions.items():
        target = context["test"][2]
        scale, rows = score_predictions(scores["dev"], context["dev"][2], scores["test"], target)
        logits = ridge_logits(output / "ridge_residual", scores["test"]) if model == "ridge" else scores["test"]
        if logits is None:
            raise ValueError("Expected the frozen ridge win scores in the hybrid test predictions")
        losses = np.logaddexp(0.0, logits) - (target > 0) * logits
        outcomes[model] = np.column_stack((rows, losses))
        metrics[model] = dict(score_metrics(outcomes[model]), games=len(target), margin_scale=scale)
    return metrics, outcomes


def markdown(result):
    lines = [
        "# Whole-game attention on a chronological split", "",
        "The three models use identical game partitions, with one fit per model. Training covers all six seasons. "
        "All models use season-end player profiles and actual minutes. The attention models also use "
        "observed overlap, so the comparison describes completed games.", "",
        "| Partition | Games | First date | Last date |",
        "| --- | ---: | --- | --- |",
    ]
    for split, label in zip(PARTITIONS, ("Training", "Validation", "Test")):
        dates = result["split_dates"][split]
        lines.append(f"| {label} | {result['split_game_counts'][split]:,} | {dates['min']} | {dates['max']} |")
    lines.extend([
        "", "| Model | Winner accuracy | With near misses | Margin error | Test log loss |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for model, values in result["test"].items():
        lines.append(f"| {MODELS[model]} | {values['accuracy']:.2%} | "
                     f"{values['accuracy_with_near_misses']:.2%} | {values['margin_mae']:.2f} points | "
                     f"{values['log_loss']:.4f} |")
    pair = result["hybrid_minus_attention"]
    bounds = pair["bootstrap"]["intervals"]
    lo, hi = (100 * value for value in bounds["accuracy"])
    loss_lo, loss_hi = bounds["log_loss"]
    lines.extend([
        "", f"An incorrect winner gets near-miss credit when the validation-scaled margin is within "
        f"{MARGIN_TOLERANCE} points of the actual margin. Margin error is mean absolute error.", "",
        f"Compared with standalone attention on these test games, the hybrid changed winner accuracy by "
        f"{100 * pair['accuracy']:+.2f} percentage points (95% interval {lo:+.2f} to {hi:+.2f}) and "
        f"log loss by {pair['log_loss']:+.4f} (95% interval {loss_lo:+.4f} to {loss_hi:+.4f}). "
        "The paired bootstrap resamples whole test games with the fitted models held fixed.",
    ])
    return "\n".join(lines) + "\n"


def write_report(output_dir=DEFAULT_OUTPUT / "historical", data_dir=DEFAULT_DATA):
    output = Path(output_dir)
    context, counts, dates = split_context(Path(data_dir))
    metrics, outcomes = compare_models(output, context)
    delta = outcomes["ridge_residual"][:, (0, 3)] - outcomes["cross_coplay"][:, (0, 3)]
    paired = dict(zip(METRICS, delta.mean(axis=0).tolist()), bootstrap=clustered_intervals(context["test"][0], delta))
    result = dict(split_game_counts=counts, split_dates=dates, near_miss_tolerance=MARGIN_TOLERANCE,
                  test=metrics, hybrid_minus_attention=paired)
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(markdown(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "historical")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    write_report(**vars(parser.parse_args()))
