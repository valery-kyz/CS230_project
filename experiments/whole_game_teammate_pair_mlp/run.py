"""Compare fixed overlap pooling with the original learned teammate attention."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json

from ..whole_game_attention_comparison import (
    METRICS, REFERENCE, archived_predictions, metrics, read_partition, run_seed,
)
from ..whole_game_training_seasons.report import clustered_intervals
from .model import MODEL_ID, build_pair_mlp


ORIGINAL = "ridge_coplay_attention"
FRESH = "fresh_ridge_coplay_attention"
FRESH_REFERENCE = Path("experiments/whole_game_stint_point_bias/artifacts")


def train(reference, output, seeds):
    for seed in seeds:
        directory = output / f"seed_{seed}"
        report = directory / "comparison.json"
        if report.is_file():
            result = json.loads(report.read_text())
            if (result["seed"] != seed or Path(result["reference"]) != reference / f"seed_{seed}"
                    or MODEL_ID not in result["models"]):
                raise ValueError(f"Existing run at {directory} does not match the experiment")
            continue
        if directory.exists():
            raise ValueError(f"Incomplete run at {directory}. Move it aside or use a fresh directory")
        run_seed(reference, directory, seed, input_names=ATTENTION_INPUTS,
                 build_model=build_pair_mlp, model_ids=(MODEL_ID,), hybrid_flags=(True,))


def per_game_scores(predictions, labels):
    logits, _, winner = outcome(predictions)
    return np.column_stack((winner == labels, np.logaddexp(0, np.where(labels, -logits, logits))))


def compare(reference, fresh_reference, output, seeds):
    results, ids = [], []
    changes = {name: [] for name in (ORIGINAL, FRESH)}
    for seed in seeds:
        archive = reference / f"seed_{seed}"
        fresh = fresh_reference / f"seed_{seed}"
        directory = output / f"seed_{seed}"
        runs = [json.loads((folder / "comparison.json").read_text()) for folder in (fresh, directory)]
        for run in runs:
            if run["seed"] != seed or Path(run["reference"]) != archive:
                raise ValueError(f"Unmatched reference configuration for seed {seed}")

        locations = {ORIGINAL: archive / "run", FRESH: fresh, MODEL_ID: directory}
        scores, test_scores = {name: {} for name in locations}, {}
        for split in ("validation", "test"):
            data = read_partition(archive / "data", split, ())
            for name, folder in locations.items():
                saved = archived_predictions(folder, name, split, data)
                scores[name][split] = metrics(saved, data["home_win"])
                if split == "test":
                    test_scores[name] = per_game_scores(saved, data["home_win"])
        ids.append(data["game_id"])
        for name in changes:
            changes[name].append(test_scores[MODEL_ID] - test_scores[name])
        results.append({"seed": seed, "scores": scores, "test_games": len(data["game_id"]),
                        "pair_mlp": runs[1]["models"][MODEL_ID]})

    paired = {}
    for name, batches in changes.items():
        deltas = np.concatenate(batches)
        paired[name] = {
            **dict(zip(METRICS, deltas.mean(axis=0).tolist(), strict=True)),
            "bootstrap": clustered_intervals(np.concatenate(ids), deltas),
        }
    summary = {
        "seeds": seeds,
        "mean_scores": {
            name: {split: {key: mean(row["scores"][name][split][key] for row in results) for key in METRICS}
                   for split in ("validation", "test")}
            for name in results[0]["scores"]
        },
        "paired_test_mlp_minus_control": paired,
        "per_seed": results,
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "per_seed"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "compare"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--fresh-reference", type=Path, default=FRESH_REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    reference, fresh, output = (path.resolve() for path in
                                  (args.reference, args.fresh_reference, args.output_dir))
    if output.is_relative_to(reference) or output.is_relative_to(fresh):
        parser.error("Choose an output directory outside the reference runs")
    seeds = list(dict.fromkeys(args.seeds))
    if args.action == "train":
        train(reference, output, seeds)
    else:
        compare(reference, fresh, output, seeds)


if __name__ == "__main__":
    main()
