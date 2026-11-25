"""Replay the pooling comparison on the matched three- and six-season splits."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .baseline_report import ARM_LABELS, MODELS, baseline_folders
from .report import ARMS, DEFAULT_OUTPUT, SEEDS, clustered_intervals, read_json


NEW_MODELS = {
    "set_attention": "Attention with learned pooling",
    "fixed_minutes": "Attention with exact minute pooling",
    "cross_minutes": "Attention using total minutes",
}
PARTITIONS = ("train", "dev", "test")
ALIGNMENT_FIELDS = ("game_ids", "source_indices", "target_margin")
MARGIN_TOLERANCE = 5
PAIRINGS = (("fixed_minutes", "set_attention"), ("cross_coplay", "cross_minutes"))


def load_predictions(folder, split, score_field):
    path = folder / f"{split}_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        context = tuple(archive[key] for key in ALIGNMENT_FIELDS)
        scores = archive[score_field].astype(np.float64)
    games, indices, margins = context
    if (margins.ndim != 1 or not len(margins)
            or any(values.shape != margins.shape for values in (*context, scores))
            or len(np.unique(games)) != len(games) or len(np.unique(indices)) != len(indices)
            or np.any(margins == 0) or not np.isfinite(margins).all() or not np.isfinite(scores).all()):
        raise ValueError(f"Invalid predictions in {path}")
    return context, scores


def check_alignment(expected, actual, location):
    for field, expected_values, actual_values in zip(ALIGNMENT_FIELDS, expected, actual):
        np.testing.assert_array_equal(actual_values, expected_values, err_msg=f"{field} differ in {location}")


def evaluate(folder, model, expected):
    score_field = "margin" if model == "ridge" else "logits"
    predictions = {}
    for split in PARTITIONS:
        context, scores = load_predictions(folder, split, score_field)
        check_alignment(expected[split], context, f"{folder}/{split}")
        predictions[split] = scores

    dev_scores = predictions["dev"]
    denominator = np.dot(dev_scores, dev_scores)
    if denominator <= 0:
        raise ValueError(f"All validation scores are zero in {folder}")
    scale = float(np.dot(dev_scores, expected["dev"][2]) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Expected a positive validation-fitted margin scale in {folder}")

    scores, margins = predictions["test"], expected["test"][2]
    home_wins = margins > 0
    correct = (scores > 0) == home_wins
    margin_error = np.abs(scores * scale - margins)
    near_misses = (~correct) & (margin_error <= MARGIN_TOLERANCE)
    losses = np.logaddexp(0.0, scores) - home_wins * scores if model != "ridge" else None
    log_loss = None if losses is None else float(losses.mean())
    test = dict(games=len(scores), correct=int(correct.sum()), near_misses=int(near_misses.sum()),
                accuracy=float(correct.mean()), accuracy_with_near_misses=float((correct | near_misses).mean()),
                margin_mae=float(margin_error.mean()), log_loss=log_loss)
    saved = read_json(folder / "test_metrics.json")
    if saved["games"] != test["games"] or not np.isclose(saved["accuracy"], test["accuracy"], atol=1e-9):
        raise ValueError(f"Saved test accuracy disagrees with replay in {folder}")
    if log_loss is not None and not np.isclose(saved["log_loss"], log_loss, rtol=1e-7, atol=1e-9):
        raise ValueError(f"Saved test log loss disagrees with replay in {folder}")
    fit = read_json(folder / "metrics.json")
    if fit.get("test_used_during_training") or fit["splits"]["train"]["games"] != len(expected["train"][0]):
        raise ValueError(f"Unexpected training protocol in {folder}")
    metrics = dict(test, margin_scale=scale, train_games=len(expected["train"][0]),
                   best_epoch=fit.get("best_epoch"))
    per_game = None if losses is None else np.column_stack((correct, losses))
    return metrics, per_game


def compare_seed(reference_dir, output_dir, seed, new_models):
    expected = {}
    results = {}
    per_game = {}
    for arm in ARMS:
        relative = Path(arm) / f"seed_{seed}"
        reference = reference_dir / relative
        expected[arm] = {
            split: load_predictions(reference, split, "logits")[0] for split in PARTITIONS
        }
        for left, right in combinations(PARTITIONS, 2):
            first, second = expected[arm][left], expected[arm][right]
            if any(np.intersect1d(a, b).size for a, b in zip(first[:2], second[:2])):
                raise ValueError(f"Overlapping {left} and {right} partitions for {arm}, seed {seed}")
        folders = baseline_folders(reference_dir / "baselines", arm, seed)
        folders.update({model: output_dir / relative / model for model in new_models})
        folders["cross_coplay"] = reference
        data_dir = Path(read_json(reference / "config.json")["data_dir"]).resolve()
        results[arm], per_game[arm] = {}, {}
        for model, folder in folders.items():
            config = read_json(folder / "config.json")
            if (config["variant"] != model or config["seed"] != seed or config.get("smoke_test_only")
                    or config.get("test_used_during_training") or Path(config["data_dir"]).resolve() != data_dir):
                raise ValueError(f"Unexpected model or data configuration in {folder}")
            results[arm][model], per_game[arm][model] = evaluate(folder, model, expected[arm])

    for split in ("dev", "test"):
        check_alignment(expected[ARMS[0]][split], expected[ARMS[1]][split], f"{split}, seed {seed}")
    return results, expected[ARMS[0]]["test"][0], per_game


def paired_differences(ids, per_seed, labels):
    pairs = []
    for arm in ARMS:
        for first, second in PAIRINGS:
            if first in labels and second in labels:
                delta = np.concatenate([seed[arm][first] - seed[arm][second] for seed in per_seed])
                pairs.append(dict(arm=arm, first=first, second=second,
                                  accuracy=float(delta[:, 0].mean()), log_loss=float(delta[:, 1].mean()),
                                  intervals=clustered_intervals(ids, delta)["intervals"]))
    return pairs


def render_markdown(results, labels):
    lines = [
        "# Pooling and attention models on matched whole-game splits", "",
        f"Both training windows use the same held-out games within each split. "
        f"The table covers {results['test_predictions']:,} test predictions on "
        f"{results['unique_test_games']:,} distinct games per training window. "
        "Inputs include season-end profiles and actual minutes. Actual-overlap attention also uses observed pair overlap. "
        "These scores describe completed games.", "",
        f"Winner accuracy uses the sign of the original score. With near-miss credit, a wrong winner also counts "
        f"when the predicted home-minus-away margin is within {MARGIN_TOLERANCE} points of the final margin. "
        "For every model and split, we fit one positive multiplier on validation scores to estimate point margins. "
        "The multiplier leaves each winner pick unchanged. Log loss uses the original probabilities.", "",
    ]
    for arm in ARMS:
        lines.extend([
            f"## {ARM_LABELS[arm]}", "",
            "| Model | Winner accuracy | With near misses | Mean absolute margin error | Test log loss |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for model, label in labels.items():
            score = results["pooled_test"][arm][model]
            loss = "—" if score["log_loss"] is None else f"{score['log_loss']:.4f}"
            lines.append(f"| {label} | {score['accuracy']:.2%} | {score['accuracy_with_near_misses']:.2%} | "
                         f"{score['margin_mae']:.2f} points | {loss} |")
        lines.append("")
    if results["paired_differences"]:
        lines.extend([
            "## Paired model comparisons", "",
            "Differences are first model minus second. Brackets show 95% intervals from resampling whole games. "
            "The resampling keeps repeated appearances of each game together and holds the fitted models fixed.", "",
            "| Training window | First model vs. second | Winner accuracy change | Test log loss change |",
            "| --- | --- | ---: | ---: |",
        ])
        for pair in results["paired_differences"]:
            accuracy_low, accuracy_high = (100 * bound for bound in pair["intervals"]["accuracy"])
            loss_low, loss_high = pair["intervals"]["log_loss"]
            lines.append(f"| {ARM_LABELS[pair['arm']]} | {labels[pair['first']]} vs. {labels[pair['second']]} | "
                         f"{100 * pair['accuracy']:+.2f} pp [{accuracy_low:+.2f}, {accuracy_high:+.2f}] | "
                         f"{pair['log_loss']:+.4f} [{loss_low:+.4f}, {loss_high:+.4f}] |")
        lines.append("")
    return "\n".join(lines)


def write_report(output_dir=DEFAULT_OUTPUT / "pooling", reference_dir=DEFAULT_OUTPUT, *,
                 new_models=tuple(NEW_MODELS), seeds=SEEDS):
    output_dir, reference_dir = Path(output_dir), Path(reference_dir)
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Require distinct paired split seeds")
    labels = {**MODELS, **{name: NEW_MODELS[name] for name in new_models}}
    by_seed, game_ids, per_game = zip(*(compare_seed(reference_dir, output_dir, seed, new_models) for seed in seeds))
    ids = np.concatenate(game_ids)
    pooled = {}
    for arm in ARMS:
        pooled[arm] = {}
        for model in labels:
            rows = [seed_result[arm][model] for seed_result in by_seed]
            games = sum(row["games"] for row in rows)
            correct = sum(row["correct"] for row in rows)
            near_misses = sum(row["near_misses"] for row in rows)
            margin_mae = sum(row["games"] * row["margin_mae"] for row in rows) / games
            log_loss = None if model == "ridge" else sum(row["games"] * row["log_loss"] for row in rows) / games
            pooled[arm][model] = dict(games=games, correct=correct, near_misses=near_misses, accuracy=correct / games,
                                      accuracy_with_near_misses=(correct + near_misses) / games, margin_mae=margin_mae,
                                      log_loss=log_loss)
    result = dict(status="complete", seeds=seeds, test_predictions=len(ids), unique_test_games=len(np.unique(ids)),
                  near_miss_tolerance=MARGIN_TOLERANCE, pooled_test=pooled, by_seed=dict(zip(seeds, by_seed)),
                  paired_differences=paired_differences(ids, per_game, labels))
    (output_dir / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output_dir / "RESULTS.md").write_text(render_markdown(result, labels) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "pooling")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--new-models", nargs="+", choices=NEW_MODELS, default=tuple(NEW_MODELS))
    write_report(**vars(parser.parse_args()))
