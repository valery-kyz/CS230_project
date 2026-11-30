"""Fit attention variants against the archived whole-game Keras references."""

import argparse
import json
from pathlib import Path
from statistics import mean

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models import ridge
from nba_lineup_demo.train import _fit_attention, _write_json

REFERENCE = Path("project_demo/artifacts/fresh_keras_20261124T200940Z/results/opening-fill/9_seasons")
BASELINES = ("ridge", "coplay_attention", "ridge_coplay_attention")
METRICS = ("winner_accuracy", "win_log_loss")


def read_partition(data_dir, split, input_names):
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as arrays:
        return {key: arrays[key] for key in (*input_names, "game_id", "home_win", "margin")}


def score(model, data, input_names):
    batches = []
    for start in range(0, len(data["game_id"]), 256):
        inputs = {key: data[key][start:start + 256] for key in input_names}
        batches.append(model(inputs, training=False))
    return {key: np.concatenate([np.asarray(batch[key]).reshape(-1) for batch in batches])
            for key in batches[0]}


def metrics(scores, labels):
    logits, _, winners = outcome(scores)
    return {
        "winner_accuracy": float(np.mean(winners == labels)),
        "win_log_loss": float(np.mean(np.logaddexp(0, np.where(labels, -logits, logits)))),
    }


def archived_predictions(run_dir, model_id, split, data):
    saved = pd.read_parquet(run_dir / model_id / f"predictions-{split}.parquet")
    np.testing.assert_array_equal(saved["game_id"], data["game_id"])
    np.testing.assert_array_equal(saved["home_win"], data["home_win"])
    return saved


def evaluate(model, data, path, input_names):
    scores = score(model, data, input_names)
    _, probability, winners = outcome(scores)
    pd.DataFrame({
        "game_id": data["game_id"], "home_win": data["home_win"],
        "actual_margin": data["margin"], "home_win_probability": probability,
        "predicted_winner": np.where(winners, "home", "away"), **scores,
    }).to_parquet(path, index=False)
    return metrics(scores, data["home_win"])


def run_seed(reference, output, seed, *, input_names, build_model, model_ids,
             hybrid_flags=(False, True), training_input_overrides=None):
    original = reference.resolve() / f"seed_{seed}"
    original_run = original / "run"
    data_dir = original / "data"

    settings = json.loads((original_run / "run.json").read_text())
    if (settings["seed"], settings["split_strategy"], settings["training_seasons"],
            settings["profile_timing"]) != (seed, "shuffled", 9, "opening-fill"):
        raise ValueError(f"Unexpected reference configuration at {original_run}")
    if (Path(settings["data_dir"]).is_absolute()
            or (original_run / settings["data_dir"]).resolve() != data_dir):
        raise ValueError(f"Reference model and prepared data are not paired at {original}")

    training, validation, test = (read_partition(data_dir, name, input_names)
                                  for name in ("train", "validation", "test"))
    ids = np.concatenate([part["game_id"] for part in (training, validation, test)])
    if len(ids) != len(np.unique(ids)):
        raise ValueError("Game IDs must be distinct across and within the three partitions")
    train_wins = training["home_win"].astype(np.float32)[:, None]
    validation_wins = validation["home_win"].astype(np.float32)[:, None]
    train_inputs = {key: training[key] for key in input_names}
    val_inputs = {key: validation[key] for key in input_names}

    result = {
        "seed": seed, "reference": str(original), "epochs": settings["epochs"],
        "batch_size": settings["batch_size"],
        # The first archive did not record the optimizer rate in run.json.
        "learning_rate": settings.get("learning_rate", 0.001),
        "games": {"train": len(train_wins), "validation": len(validation_wins), "test": len(test["game_id"])},
        "models": {},
    }
    prior_metrics = json.loads((original_run / "metrics-test.json").read_text())["models"]
    for model_id in BASELINES:
        predictions = archived_predictions(original_run, model_id, "test", test)
        measured = metrics(predictions, test["home_win"])
        np.testing.assert_allclose(list(measured.values()), [prior_metrics[model_id][key] for key in METRICS],
                                   rtol=0, atol=1e-10)
        result["models"][model_id] = {"test": measured}

    design = ridge.roster_difference(training)
    offsets, _ = ridge.crossfit_ridge(design, training["margin"], seed)
    scale = ridge.fit_probability_scale(offsets, train_wins[:, 0])
    frozen_ridge = keras.saving.load_model(original_run / "ridge/model.keras", compile=False, safe_mode=True)
    np.testing.assert_allclose(scale, np.asarray(frozen_ridge.get_layer("frozen_ridge").scale), rtol=0, atol=1e-10)
    ridge_val = score(frozen_ridge, validation, ridge.CORE_INPUTS)["logit"]
    ridge_archive = archived_predictions(original_run, "ridge", "validation", validation)
    np.testing.assert_allclose(ridge_val, ridge_archive["logit"], rtol=0, atol=1e-10)

    frequency = float(train_wins.mean())
    home_bias = np.log(frequency / (1 - frequency))
    width = training["home_weights"].shape[1]
    output.mkdir(parents=True)
    for model_id, hybrid in zip(model_ids, hybrid_flags, strict=True):
        print(f"Seed {seed} · {model_id}", flush=True)
        keras.utils.set_random_seed(seed)
        directory = output / model_id
        directory.mkdir()
        fit, export = build_model(width, home_bias, frozen_ridge if hybrid else None)
        fit_train, fit_val = train_inputs, val_inputs
        if training_input_overrides is not None:
            overrides = training_input_overrides(model_id, data_dir, training)
            fit_train = {**fit_train, **overrides}
        if hybrid:
            fit_train = {**fit_train, "ridge_offset": (scale * offsets)[:, None]}
            fit_val = {**val_inputs, "ridge_offset": ridge_val[:, None]}
        selected = _fit_attention(
            fit, fit_train, fit_val, train_wins, validation_wins, directory, result["epochs"],
            debug=False, profile_batch=None, include_initial=hybrid,
            learning_rate=result["learning_rate"], batch_size=result["batch_size"],
        )
        export.save(directory / "model.keras")
        saved = keras.saving.load_model(directory / "model.keras", compile=False, safe_mode=True)
        result["models"][model_id] = {
            "test": evaluate(saved, test, directory / "predictions-test.parquet", input_names),
            "validation": evaluate(saved, validation, directory / "predictions-validation.parquet", input_names),
            "selected_epoch": selected, "neural_parameters": fit.count_params(),
        }
    _write_json(output / "comparison.json", result)
    return result


def summarize(results, model_ids):
    model_names = BASELINES + model_ids
    return {
        "seeds": [result["seed"] for result in results],
        "mean_test": {
            model: {key: mean(result["models"][model]["test"][key] for result in results) for key in METRICS}
            for model in model_names
        },
        "per_seed": results,
    }


def main(description, *, input_names, build_model, model_ids):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    reference = args.reference.resolve()
    output = args.output_dir.resolve()
    if output.is_relative_to(reference):
        parser.error("Use an output directory outside the reference archive")
    results = []
    for seed in dict.fromkeys(args.seeds):
        directory = output / f"seed_{seed}"
        existing = directory / "comparison.json"
        if existing.is_file():
            result = json.loads(existing.read_text())
            if (result["seed"] != seed or Path(result["reference"]) != reference / f"seed_{seed}"
                    or set(result["models"]) != set(BASELINES + model_ids)):
                parser.error(f"Existing results at {directory} use another reference or model")
        else:
            result = run_seed(reference, directory, seed, input_names=input_names,
                              build_model=build_model, model_ids=model_ids)
        results.append(result)
    summary = summarize(results, model_ids)
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary["mean_test"], indent=2))
