"""Compare winner baselines and overlap attention on the matched recent test games."""

import argparse
import json
from pathlib import Path

import numpy as np

from .report import ARMS, DEFAULT_OUTPUT, SEEDS, clustered_intervals, load_seed, read_json, score_predictions


MODELS = {
    "constant": "Training home-win rate",
    "ridge": "Linear ridge",
    "logistic": "Linear logistic regression",
    "mean_pool": "Compact minute-pooled MLP",
    "cross_coplay": "Actual-overlap attention",
}
ARM_LABELS = dict(recent_only="Three recent seasons", all_six="All six seasons")


def baseline_folders(output, arm, seed):
    parent = output / arm / f"seed_{seed}"
    return dict(constant=parent / "constant", ridge=parent / f"ridge_seed{seed}",
                logistic=parent / f"logistic_seed{seed}", mean_pool=parent / "mean_pool")


def score_ridge(run_dir, measured):
    with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as predictions:
        games, indices = predictions["game_ids"], predictions["source_indices"]
        margins, scores = predictions["target_margin"], predictions["margin"]
    if (scores.ndim != 1 or not len(scores) or margins.shape != scores.shape
            or not np.isfinite(scores).all() or np.any(margins == 0)):
        raise ValueError(f"Invalid ridge predictions in {run_dir}")
    correct = (scores > 0) == (margins > 0)
    if measured["games"] != len(scores) or not np.isclose(correct.mean(), measured["accuracy"], rtol=1e-7, atol=1e-9):
        raise ValueError(f"Saved ridge accuracy disagrees with prediction replay in {run_dir}")
    return games, indices, margins, correct.astype(float)[:, None]


def compare_seed(output, reference_dir, seed):
    reference, raw = load_seed(reference_dir, seed)
    details, predictions = {}, {}
    for arm in ARMS:
        expected = raw[arm]["test"]
        train_count = reference["arms"][arm]["train_games"]
        data_dir = Path(read_json(reference_dir / arm / f"seed_{seed}" / "config.json")["data_dir"])
        details[arm] = {"cross_coplay": reference["arms"][arm]["test"]}
        predictions[arm] = {"cross_coplay": expected[3]}
        for model, path in baseline_folders(output, arm, seed).items():
            fit = read_json(path / "metrics.json")
            config_path = path / "config.json"
            if config_path.exists():
                config = read_json(config_path)
                if (config.get("seed", seed) != seed or config.get("variant", model) != model
                        or config.get("test_used_during_training", False)
                        or Path(config.get("data_dir", data_dir)).resolve() != data_dir.resolve()):
                    raise ValueError(f"Fit used different settings or inputs in {path}")
            if fit["splits"]["train"]["games"] != train_count:
                raise ValueError(f"Training game count differs from overlap attention in {path}")

            measured = read_json(path / "test_metrics.json")
            if model == "ridge":
                scores = score_ridge(path, measured)
            else:
                scores = score_predictions(path, data_dir, "test", measured)
            for label, baseline, original in zip(("game IDs", "source indices", "target margins"), scores[:3], expected[:3]):
                np.testing.assert_array_equal(baseline, original, err_msg=f"{label} differ in {path}")
            details[arm][model] = dict(games=measured["games"], accuracy=measured["accuracy"],
                                       log_loss=None if model == "ridge" else measured["log_loss"])
            predictions[arm][model] = scores[3]
    return dict(seed=seed, models=details), predictions, raw["recent_only"]["test"][0]


def markdown(results):
    means = results["mean_metrics"]
    lines = ["# Whole-game baseline comparison on matched recent test games", "",
             "All models are evaluated on the same recent games within each split. The six-season training arm adds "
             "2020–21 through 2022–23 to the shared recent training games. Train and held-out features use the same "
             "cleaning and preprocessing within each seed. Player profiles use season-end stats and minutes are observed, "
             "so these are retrospective results.", "",
             "| Model | Three-season test accuracy | Six-season test accuracy | Three-season test log loss | Six-season test log loss |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for model, label in MODELS.items():
        a, b = (means[arm][model] for arm in ARMS)
        losses = ["—" if score["log_loss"] is None else f"{score['log_loss']:.4f}" for score in (a, b)]
        lines.append(f"| {label} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {losses[0]} | {losses[1]} |")

    lines.extend(["", "Scores are means across the three split seeds. Ridge predicts the winner from the sign of its point "
                  "margin. Logistic regression and ridge use minute-weighted team feature differences. The compact MLP "
                  "pools the player representations by observed minutes.", "",
                  "## Paired test differences for overlap attention", "",
                  "| Training data | Accuracy gain over ridge | Accuracy gain over compact MLP | Log loss change from compact MLP |",
                  "| --- | ---: | ---: | ---: |"])
    for arm in ARMS:
        differences = results["paired_test"][arm]
        mlp = differences["mean_pool"]
        acc_low, acc_high = (100 * v for v in mlp["bootstrap"]["intervals"]["accuracy"])
        loss_low, loss_high = mlp["bootstrap"]["intervals"]["log_loss"]
        lines.append(f"| {ARM_LABELS[arm]} | {100*differences['ridge']['accuracy']:+.2f} pp | "
                     f"{100*mlp['accuracy']:+.2f} pp [{acc_low:+.2f}, {acc_high:+.2f}] | "
                     f"{mlp['log_loss']:+.4f} [{loss_low:+.4f}, {loss_high:+.4f}] |")
    lines.extend(["", "Brackets show 95% intervals from resampling test games, keeping repeated appearances of a game "
                  "together and holding the fitted models fixed.", ""])
    return "\n".join(lines)


def write_report(output_dir=DEFAULT_OUTPUT / "baselines", reference_dir=DEFAULT_OUTPUT, seeds=SEEDS):
    output, reference = Path(output_dir), Path(reference_dir)
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Require distinct paired split seeds")
    details, raw, games = zip(*(compare_seed(output, reference, seed) for seed in seeds))
    ids = np.concatenate(games)
    means, paired = {}, {}
    for arm in ARMS:
        means[arm] = {}
        for model in MODELS:
            test_scores = [row["models"][arm][model] for row in details]
            means[arm][model] = dict(accuracy=float(np.mean([r["accuracy"] for r in test_scores])),
                log_loss=None if model == "ridge" else float(np.mean([r["log_loss"] for r in test_scores])))
        overlap = np.concatenate([record[arm]["cross_coplay"] for record in raw])
        ridge = np.concatenate([record[arm]["ridge"][:, 0] for record in raw])
        mlp = np.concatenate([record[arm]["mean_pool"] for record in raw])
        differences = overlap - mlp
        paired[arm] = {"ridge": dict(accuracy=float((overlap[:, 0] - ridge).mean())),
                       "mean_pool": dict(accuracy=float(differences[:, 0].mean()), log_loss=float(differences[:, 1].mean()),
                                         bootstrap=clustered_intervals(ids, differences))}
    results = dict(status="complete", seeds=seeds, paired_predictions=len(ids), unique_test_games=len(np.unique(ids)),
                   mean_metrics=means, paired_test=paired, by_seed=details)
    (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(markdown(results))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "baselines")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_OUTPUT)
    write_report(**vars(parser.parse_args()))
