"""Compare saved test predictions and probe teammate duration on validation games."""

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
    METRICS, REFERENCE, archived_predictions, metrics, read_partition, score,
)
from . import model as _model  # Register the experimental Keras layers.


FAMILIES = {
    "standalone": ("coplay_attention", "qk_norm_attention", "qk_norm_mask_only_attention"),
    "hybrid": ("ridge_coplay_attention", "ridge_qk_norm_attention", "ridge_qk_norm_mask_only_attention"),
}
STAGES = ("teammate", "opponent")
OVERLAP_INPUTS = ("home_coplay", "away_coplay")
ATTENTION_MEASURES = (
    "observed_peak_over_99_fraction",
    "mask_only_peak_over_99_fraction",
    "top_key_changed_fraction",
    "mean_total_variation",
)


def attention_rows(observed, mask_only):
    mask = np.asarray(observed["pair_mask"])
    np.testing.assert_array_equal(mask, mask_only["pair_mask"])
    full_weights = np.asarray(observed["attention_weights"])
    masked_weights = np.asarray(mask_only["attention_weights"])
    eligible = np.broadcast_to((mask.sum(axis=-1) >= 2)[:, None, :], full_weights.shape[:-1])
    full_rows, masked_rows = full_weights[eligible], masked_weights[eligible]
    return np.column_stack((
        full_rows.max(axis=-1) > 0.99,
        masked_rows.max(axis=-1) > 0.99,
        full_rows.argmax(axis=-1) != masked_rows.argmax(axis=-1),
        np.abs(full_rows - masked_rows).sum(axis=-1) / 2,
    ))


def validation_intervention(checkpoint, validation):
    model = keras.saving.load_model(checkpoint, compile=False, safe_mode=True)
    # Equal positive values cancel from the row softmax while keeping the mask.
    mask_only = {
        **validation,
        **{key: (validation[key] > 0).astype(validation[key].dtype) for key in OVERLAP_INPUTS},
    }
    rows = {stage: [] for stage in STAGES}
    games = len(validation["game_id"])
    for start in range(0, games, 64):
        batch = slice(start, start + 64)
        observed_weights = inspect_attention(model, {key: validation[key][batch] for key in ATTENTION_INPUTS})
        mask_only_weights = inspect_attention(model, {key: mask_only[key][batch] for key in ATTENTION_INPUTS})
        for stage in STAGES:
            for side in ("home", "away"):
                direction = f"{side}_{stage}"
                rows[stage].append(attention_rows(observed_weights[direction], mask_only_weights[direction]))

    result = {}
    for stage, batches in rows.items():
        values = np.concatenate(batches)
        result[stage] = {
            "eligible_rows": len(values),
            **dict(zip(ATTENTION_MEASURES, values.mean(axis=0, dtype=np.float64).tolist(), strict=True)),
        }

    labels = validation["home_win"]
    full_scores = score(model, validation, ATTENTION_INPUTS)
    masked_scores = score(model, mask_only, ATTENTION_INPUTS)
    _, full_probability, full_winner = outcome(full_scores)
    _, masked_probability, masked_winner = outcome(masked_scores)
    probability_change = np.abs(full_probability - masked_probability)
    full_metrics, masked_metrics = metrics(full_scores, labels), metrics(masked_scores, labels)
    result["predictions"] = {
        "games": games,
        "mean_absolute_probability_change": float(probability_change.mean()),
        "p95_absolute_probability_change": float(np.quantile(probability_change, 0.95)),
        "winner_changed_fraction": float(np.mean(full_winner != masked_winner)),
        "mask_only_minus_observed_log_loss": masked_metrics["win_log_loss"] - full_metrics["win_log_loss"],
        "mask_only_minus_observed_accuracy": masked_metrics["winner_accuracy"] - full_metrics["winner_accuracy"],
    }
    return result


def paired_deltas(test_metrics):
    contrasts = {}
    for family, (reference, observed, mask_only) in FAMILIES.items():
        contrasts[family] = {
            "normalized_observed_minus_reference": {key: test_metrics[observed][key] - test_metrics[reference][key]
                                                    for key in METRICS},
            "normalized_mask_only_minus_reference": {key: test_metrics[mask_only][key] - test_metrics[reference][key]
                                                     for key in METRICS},
            "normalized_observed_minus_mask_only": {key: test_metrics[observed][key] - test_metrics[mask_only][key]
                                                    for key in METRICS},
        }
    return contrasts


def analyze_seed(reference, output, seed):
    seed_dir = reference / f"seed_{seed}"
    original = seed_dir / "run"
    observed = output / "observed" / f"seed_{seed}"
    mask_only = output / "mask-only" / f"seed_{seed}"
    archived = json.loads((original / "metrics-test.json").read_text())["models"]
    comparisons = [json.loads((directory / "comparison.json").read_text()) for directory in (observed, mask_only)]
    for record in comparisons:
        if record["seed"] != seed or Path(record["reference"]).resolve() != seed_dir:
            raise ValueError(f"Experimental results do not match seed {seed} at {seed_dir}")
    test = read_partition(seed_dir / "data", "test", ())
    validation = read_partition(seed_dir / "data", "validation", ATTENTION_INPUTS)
    test_metrics = {}
    intervention = {}
    model_locations = [("ridge", original, archived["ridge"], False)]
    for base, with_prior, without_prior in FAMILIES.values():
        model_locations.extend((
            (base, original, archived[base], True),
            (with_prior, observed, comparisons[0]["models"][with_prior]["test"], True),
            (without_prior, mask_only, comparisons[1]["models"][without_prior]["test"], True),
        ))
    for model_id, directory, saved_metrics, probe in model_locations:
        predictions = archived_predictions(directory, model_id, "test", test)
        measured = metrics(predictions, test["home_win"])
        np.testing.assert_allclose([measured[key] for key in METRICS],
                                   [saved_metrics[key] for key in METRICS], rtol=0, atol=1e-10)
        test_metrics[model_id] = measured
        if probe:
            intervention[model_id] = validation_intervention(directory / model_id / "model.keras", validation)
    return {
        "seed": seed,
        "test_games": len(test["game_id"]),
        "validation_games": len(validation["game_id"]),
        "test_metrics": test_metrics,
        "paired_test_deltas": paired_deltas(test_metrics),
        "validation_interventions": intervention,
    }


def summarize(results):
    mean_test = {
        name: {key: mean(result["test_metrics"][name][key] for result in results) for key in METRICS}
        for name in results[0]["test_metrics"]
    }
    mean_validation = {}
    for name, sections in results[0]["validation_interventions"].items():
        mean_validation[name] = {}
        for section, values in sections.items():
            mean_validation[name][section] = {
                key: mean(result["validation_interventions"][name][section][key] for result in results)
                for key in values if key not in {"games", "eligible_rows"}
            }
    return {
        "seeds": [result["seed"] for result in results],
        "mean_test": mean_test,
        "mean_paired_test_deltas": paired_deltas(mean_test),
        "mean_validation_interventions": mean_validation,
        "per_seed": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory containing observed and mask-only.")
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    reference, output = args.reference.resolve(), args.output_dir.resolve()
    results = [analyze_seed(reference, output, seed) for seed in dict.fromkeys(args.seeds)]
    summary = summarize(results)
    path = output / "diagnostics.json"
    _write_json(path, summary)
    print(json.dumps(summary["mean_test"], indent=2))
    print(f"Saved paired diagnostics to {path}")


if __name__ == "__main__":
    main()
