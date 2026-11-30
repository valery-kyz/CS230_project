"""Compare BCE-only teammate pair attention on the archived whole-game splits."""

import argparse
import json
from pathlib import Path
from statistics import mean

import keras
import numpy as np

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from nba_lineup_demo.train import _write_json

from ..whole_game_attention_comparison import (
    METRICS, REFERENCE, archived_predictions, metrics, read_partition, run_seed, score,
)
from ..whole_game_training_seasons.report import clustered_intervals
from .model import MODEL_ID, build_pair_attention


NORMALIZED_REFERENCE = Path("experiments/whole_game_teammate_qk_norm/artifacts/observed")
NORMALIZED_ID = "ridge_qk_norm_attention"
ORIGINAL_ID = "ridge_coplay_attention"


def measure_validation_impact(model, validation):
    """Disable only the learned pair term within the frozen checkpoint."""
    gate = model.get_layer("coplay_backbone").teammate.pair_gate

    def attention_choices():
        choices = []
        for start in range(0, len(validation["game_id"]), 128):
            inputs = {key: validation[key][start:start + 128] for key in ATTENTION_INPUTS}
            details = inspect_attention(model, inputs)
            for side in ("home_teammate", "away_teammate"):
                weights = np.asarray(details[side]["attention_weights"])
                eligible = np.asarray(details[side]["pair_mask"]).sum(axis=-1) >= 2
                rows = np.broadcast_to(eligible[:, None, :], weights.shape[:-1])
                choices.append(np.column_stack((weights.argmax(axis=-1)[rows],
                                                weights.max(axis=-1)[rows])))
        return np.concatenate(choices)

    full = score(model, validation, ATTENTION_INPUTS)
    full_choices = attention_choices()
    try:
        gate.assign(0.0)
        masked = score(model, validation, ATTENTION_INPUTS)
        masked_choices = attention_choices()
    finally:
        gate.assign(1.0)
    _, full_probability, full_winner = outcome(full)
    _, masked_probability, masked_winner = outcome(masked)
    before, after = (metrics(scores, validation["home_win"]) for scores in (full, masked))
    return {
        "mean_absolute_probability_change": float(np.mean(np.abs(full_probability - masked_probability))),
        "winner_changed_fraction": float(np.mean(full_winner != masked_winner)),
        "teammate_top_key_changed_fraction": float(np.mean(full_choices[:, 0] != masked_choices[:, 0])),
        "teammate_peak_over_99_fraction": float(np.mean(full_choices[:, 1] > 0.99)),
        "off_minus_on_log_loss": after["win_log_loss"] - before["win_log_loss"],
    }


def game_metrics(predictions, winners):
    logits, _, predicted = outcome(predictions)
    losses = np.logaddexp(0, np.where(winners, -logits, logits))
    return np.column_stack((predicted == winners, losses))


def summarize(reference, normalized, output, seeds):
    rows, game_ids, differences = [], [], []
    for seed in seeds:
        original = reference / f"seed_{seed}"
        candidate = output / f"seed_{seed}"
        control = normalized / f"seed_{seed}"
        for root in (candidate, control):
            run = json.loads((root / "comparison.json").read_text())
            if run["seed"] != seed or Path(run["reference"]) != original:
                raise ValueError(f"Run at {root} does not match the reference")
        validation, test = (read_partition(original / "data", split, ATTENTION_INPUTS)
                            for split in ("validation", "test"))
        locations = {
            ORIGINAL_ID: original / "run",
            NORMALIZED_ID: control,
            MODEL_ID: candidate,
        }
        scores = {
            model_id: {split: metrics(archived_predictions(directory, model_id, split, data), data["home_win"])
                       for split, data in (("validation", validation), ("test", test))}
            for model_id, directory in locations.items()
        }
        paired = [
            game_metrics(archived_predictions(locations[model_id], model_id, "test", test), test["home_win"])
            for model_id in (NORMALIZED_ID, MODEL_ID)
        ]
        game_ids.append(test["game_id"])
        differences.append(paired[1] - paired[0])
        model = keras.saving.load_model(candidate / MODEL_ID / "model.keras", compile=False, safe_mode=True)
        rows.append({"seed": seed, "scores": scores, "test_games": len(test["game_id"]),
                     "validation_pair_bias_ablation": measure_validation_impact(model, validation)})
    changes = np.concatenate(differences)
    result = {
        "seeds": seeds,
        "mean_scores": {
            name: {split: {key: mean(row["scores"][name][split][key] for row in rows) for key in METRICS}
                   for split in ("validation", "test")}
            for name in rows[0]["scores"]
        },
        "paired_test_vs_normalized": {
            **dict(zip(METRICS, changes.mean(axis=0).tolist(), strict=True)),
            "bootstrap": clustered_intervals(np.concatenate(game_ids), changes),
        },
        "mean_validation_pair_bias_ablation": {
            key: mean(row["validation_pair_bias_ablation"][key] for row in rows)
            for key in rows[0]["validation_pair_bias_ablation"]
        },
        "per_seed": rows,
    }
    _write_json(output / "summary.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "per_seed"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "summarize"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--normalized-reference", type=Path, default=NORMALIZED_REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    reference, normalized, output = (path.resolve() for path in
                                     (args.reference, args.normalized_reference, args.output_dir))
    seeds = list(dict.fromkeys(args.seeds))
    if output.is_relative_to(reference) or output.is_relative_to(normalized):
        parser.error("Choose an output directory outside the reference archives")
    if args.action == "summarize":
        summarize(reference, normalized, output, seeds)
        return
    for seed in seeds:
        directory = output / f"seed_{seed}"
        result_path = directory / "comparison.json"
        if result_path.is_file():
            run = json.loads(result_path.read_text())
            if run["seed"] != seed or Path(run["reference"]) != reference / f"seed_{seed}" or MODEL_ID not in run["models"]:
                raise ValueError(f"Existing run at {directory} does not match this experiment")
            continue
        if directory.exists():
            raise ValueError(f"Incomplete run at {directory}. Move it aside or use a fresh output directory")
        run_seed(reference, directory, seed, input_names=ATTENTION_INPUTS,
                 build_model=build_pair_attention, model_ids=(MODEL_ID,), hybrid_flags=(True,))


if __name__ == "__main__":
    main()
