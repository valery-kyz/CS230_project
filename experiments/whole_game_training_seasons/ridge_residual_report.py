"""Evaluate a learned actual-overlap correction to the fixed ridge forecast."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .baseline_report import ARM_LABELS, baseline_folders
from .pooling_report import MARGIN_TOLERANCE, PARTITIONS, check_alignment, load_predictions
from .report import ARMS, DEFAULT_OUTPUT, SEEDS, SPLITS, clustered_intervals, read_json
from .ridge_overlap_report import METRICS as MARGIN_METRICS, score_predictions


MODELS = {
    "ridge": "Linear ridge",
    "cross_coplay": "Actual-overlap attention",
    "ridge_residual": "Ridge with learned attention correction",
}


def ridge_logits(folder, margins):
    with np.load(folder / "test_predictions.npz", allow_pickle=False) as archive:
        if "ridge_base_logit" not in archive:
            return None
        logits = archive["ridge_base_logit"].astype(np.float64)
    if (logits.shape != margins.shape or not np.isfinite(logits).all()
            or not np.array_equal(logits > 0, margins > 0)):
        raise ValueError(f"Invalid fixed ridge scores in {folder}")
    return logits


def score_metrics(per_game):
    metrics = dict(zip(MARGIN_METRICS, per_game[:, :3].mean(axis=0).tolist()))
    metrics["log_loss"] = (float(per_game[:, 3].mean()) if np.isfinite(per_game[:, 3]).all() else None)
    return metrics


def compare_seed(output, reference, seed):
    details, predictions = {}, {}
    expected = None
    for arm in ARMS:
        relative = Path(arm) / f"seed_{seed}"
        folders = {
            "ridge": baseline_folders(reference / "baselines", arm, seed)["ridge"],
            "cross_coplay": reference / relative,
            "ridge_residual": output / relative,
        }
        attention = {split: load_predictions(folders["cross_coplay"], split, "logits") for split in PARTITIONS}
        context = {split: records[0] for split, records in attention.items()}
        for left, right in combinations(PARTITIONS, 2):
            if any(np.intersect1d(a, b).size for a, b in zip(context[left][:2], context[right][:2])):
                raise ValueError(f"Overlapping {left} and {right} games for {arm}, seed {seed}")
        if expected is None:
            expected = context
        for split in SPLITS:
            check_alignment(expected[split], context[split], f"{arm}, seed {seed}, {split}")

        details[arm], predictions[arm] = {}, {}
        data_dir = Path(read_json(folders["cross_coplay"] / "config.json")["data_dir"]).resolve()
        for model, folder in folders.items():
            config = read_json(folder / "config.json")
            if (config["variant"] != model or config["seed"] != seed or config.get("smoke_test_only")
                    or config.get("test_used_during_training") or config.get("training_seasons", arm) != arm
                    or Path(config["data_dir"]).resolve() != data_dir):
                raise ValueError(f"Unexpected model or data configuration in {folder}")
            score_field = "margin" if model == "ridge" else "logits"
            scores = {}
            for split in PARTITIONS:
                actual, values = (attention[split] if model == "cross_coplay"
                                  else load_predictions(folder, split, score_field))
                check_alignment(context[split], actual, f"{folder}/{split}")
                scores[split] = values
            test_margins = context["test"][2]
            scale, outcomes = score_predictions(scores["dev"], context["dev"][2], scores["test"], test_margins)
            logits = ridge_logits(folders["ridge_residual"], scores["test"]) if model == "ridge" else scores["test"]
            log_losses = (np.full_like(test_margins, np.nan, dtype=np.float64) if logits is None
                          else np.logaddexp(0.0, logits) - (test_margins > 0) * logits)
            per_game = np.column_stack((outcomes, log_losses))
            details[arm][model] = dict(score_metrics(per_game), games=len(per_game), margin_scale=scale)
            predictions[arm][model] = per_game
    return details, predictions, expected["test"][0]


def markdown(result):
    lines = [
        "# Ridge with an actual-overlap attention correction", "",
        "The model adds the attention output to a fixed ridge win score. For the training games, "
        "ridge scores come from fits that held out the game being scored. The validation and test "
        "scores use ridge fitted on the full training set. The attention correction uses actual pair "
        "overlap and is selected by validation log loss.", "",
        f"Every model makes {result['test_predictions']:,} test predictions per training window on "
        f"the same {result['unique_test_games']:,} distinct games. The models use season-end profiles "
        "and actual minutes, so the comparison describes completed games.", "",
        f"An incorrect winner gets near-miss credit when the predicted margin is within {MARGIN_TOLERANCE} "
        "points of the actual margin. The conversion to points uses only validation games.", "",
        "| Training window | Model | Winner accuracy | With near misses | Margin error | Test log loss |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, models in result["pooled_test"].items():
        for name, values in models.items():
            log_loss = "—" if values["log_loss"] is None else f"{values['log_loss']:.4f}"
            lines.append(
                f"| {ARM_LABELS[arm]} | {MODELS[name]} | {values['accuracy']:.2%} | "
                f"{values['accuracy_with_near_misses']:.2%} | {values['margin_mae']:.2f} points | {log_loss} |"
            )
    lines.extend([
        "", "Paired differences subtract standalone attention from the hybrid. The 95% intervals "
        "resample whole test games with fitted models held fixed.", "",
        "| Training window | Winner accuracy change (95% interval) | Log loss change (95% interval) |",
        "| --- | ---: | ---: |",
    ])
    for arm, values in result["paired_test"].items():
        acc_low, acc_high = (100 * bound for bound in values["bootstrap"]["intervals"]["accuracy"])
        loss_low, loss_high = values["bootstrap"]["intervals"]["log_loss"]
        lines.append(
            f"| {ARM_LABELS[arm]} | {100 * values['accuracy']:+.2f} pp [{acc_low:+.2f}, {acc_high:+.2f}] | "
            f"{values['log_loss']:+.4f} [{loss_low:+.4f}, {loss_high:+.4f}] |"
        )
    return "\n".join(lines) + "\n"


def write_report(output_dir=DEFAULT_OUTPUT / "ridge_residual", reference_dir=DEFAULT_OUTPUT):
    output, reference = Path(output_dir), Path(reference_dir)
    details, predictions, test_ids = zip(*(compare_seed(output, reference, seed) for seed in SEEDS))
    ids = np.concatenate(test_ids)
    pooled, paired = {}, {}
    for arm in ARMS:
        per_game = {name: np.concatenate([split[arm][name] for split in predictions]) for name in MODELS}
        pooled[arm] = {name: score_metrics(rows) for name, rows in per_game.items()}
        delta = per_game["ridge_residual"][:, (0, 3)] - per_game["cross_coplay"][:, (0, 3)]
        paired[arm] = dict(zip(("accuracy", "log_loss"), delta.mean(axis=0).tolist()),
                           bootstrap=clustered_intervals(ids, delta))
    result = dict(seeds=SEEDS, test_predictions=len(ids), unique_test_games=len(np.unique(ids)),
                  near_miss_tolerance=MARGIN_TOLERANCE, pooled_test=pooled, paired_test=paired,
                  by_seed=dict(zip(SEEDS, details)))
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(markdown(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "ridge_residual")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_OUTPUT)
    write_report(**vars(parser.parse_args()))
