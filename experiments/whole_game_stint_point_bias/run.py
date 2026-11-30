"""Train the original game model with a stint-points bias available only in fitting."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from nba_lineup_demo.train import _write_json

from ..whole_game_attention_comparison import (
    METRICS, REFERENCE, archived_predictions, read_partition, run_seed, summarize,
)
from ..whole_game_training_seasons.report import clustered_intervals
from .inputs import training_point_bias


SNAPSHOT = Path("showcase-app/.data/nba-nine-seasons-seed42")
ORIGINAL = "ridge_coplay_attention"
CONTROL = "fresh_ridge_coplay_attention"
CANDIDATE = "stint_points_ridge_coplay_attention"
MODEL_IDS = (CONTROL, CANDIDATE)


def build_original(roster_width, _home_bias, ridge_model):
    return build_ridge_coplay_attention(roster_width, ridge_model)


def train(reference, snapshot, output, seeds):
    for seed in seeds:
        directory = output / f"seed_{seed}"
        recorded = directory / "comparison.json"
        if recorded.is_file():
            result = json.loads(recorded.read_text())
            if (result["seed"] != seed or Path(result["reference"]) != reference / f"seed_{seed}"
                    or not all(model in result["models"] for model in MODEL_IDS)):
                raise ValueError(f"Existing run at {directory} does not match this experiment")
            continue
        if directory.exists():
            raise ValueError(f"Incomplete run at {directory}. Move it aside or use a fresh directory")

        def training_overrides(model_id, data_dir, training):
            if model_id == CONTROL:
                return {}
            arrays, stats = training_point_bias(data_dir, training, snapshot)
            _write_json(directory / "training-pair-points.json", stats)
            print(f"Seed {seed} · training-point bias {stats}", flush=True)
            return arrays

        run_seed(reference, directory, seed, input_names=ATTENTION_INPUTS,
                 build_model=build_original, model_ids=MODEL_IDS, hybrid_flags=(True, True),
                 training_input_overrides=training_overrides)


def outcome_metrics(predictions, labels):
    logits, _, winners = outcome(predictions)
    return np.column_stack((winners == labels,
                            np.logaddexp(0, np.where(labels, -logits, logits))))


def analyze(reference, output, seeds):
    results, ids, changes = [], [], []
    for seed in seeds:
        archive = reference / f"seed_{seed}"
        directory = output / f"seed_{seed}"
        result = json.loads((directory / "comparison.json").read_text())
        if result["seed"] != seed or Path(result["reference"]) != archive:
            raise ValueError(f"Run at {directory} does not match the archive")
        test = read_partition(archive / "data", "test", ())
        control, candidate = (
            outcome_metrics(archived_predictions(directory, model, "test", test), test["home_win"])
            for model in MODEL_IDS
        )
        ids.append(test["game_id"])
        changes.append(candidate - control)
        result["training_trace"] = {}
        for model in MODEL_IDS:
            history = json.loads((directory / model / "history.json").read_text())
            result["training_trace"][model] = {
                "initial_validation_log_loss": history["initial_validation_loss"],
                "best_validation_log_loss_after_training": min(history["val_loss"]),
                "last_training_accuracy": history["accuracy"][-1],
            }
        results.append(result)

    summary = summarize(results, MODEL_IDS)
    summary["mean_validation"] = {
        name: {key: mean(row["models"][name]["validation"][key] for row in results) for key in METRICS}
        for name in MODEL_IDS
    }
    differences = np.concatenate(changes)
    summary["paired_test_vs_fresh_control"] = {
        **dict(zip(METRICS, differences.mean(axis=0).tolist(), strict=True)),
        "bootstrap": clustered_intervals(np.concatenate(ids), differences),
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "per_seed"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "analyze"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    reference, snapshot, output = (path.resolve() for path in
                                   (args.reference, args.snapshot, args.output_dir))
    if output.is_relative_to(reference) or output.is_relative_to(snapshot):
        parser.error("Choose an output directory outside the reference archive and snapshot")
    seeds = list(dict.fromkeys(args.seeds))
    if args.action == "train":
        train(reference, snapshot, output, seeds)
    else:
        analyze(reference, output, seeds)


if __name__ == "__main__":
    main()
