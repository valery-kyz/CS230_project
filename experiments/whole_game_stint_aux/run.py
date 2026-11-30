"""Train a stint-supervised game model and compare it with a BCE-only control."""

import argparse
import json
from pathlib import Path
from statistics import mean

import keras
import numpy as np
from keras import ops

from nba_lineup_demo.models import ridge
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from nba_lineup_demo.train import _plot_loss, _write_json

from ..whole_game_attention_comparison import (
    METRICS, REFERENCE, archived_predictions, evaluate, metrics, read_partition,
)
from ..whole_game_training_seasons.report import clustered_intervals
from .model import build_auxiliary_fit
from .targets import prepare_targets


SNAPSHOT = Path("showcase-app/.data/nba-nine-seasons-seed42")
BASELINE = "ridge_coplay_attention"
WEIGHTS = (0.0, 0.02, 0.10)


def pack_stint_labels(targets):
    minutes = targets["minutes"]
    denominator = np.sqrt(np.maximum(minutes, 1.0))
    residual = targets["margin_residual"] / denominator
    scale = float(np.std(residual[minutes > 0], dtype=np.float64))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The training stint residuals need a finite positive scale")
    labels = np.stack([residual / scale, minutes / denominator / scale], axis=-1)
    return labels.astype(np.float32, copy=False), scale


def stint_huber(labels, residual_rate):
    """Compare signed point margins with duration scaling, masking padded stints."""
    observed, exposure = labels[..., 0], labels[..., 1]
    residual_rate = ops.reshape(residual_rate, ops.shape(exposure))
    error = ops.abs(residual_rate * exposure - observed)
    quadratic = ops.minimum(error, 1.5)
    loss = 0.5 * ops.square(quadratic) + 1.5 * (error - quadratic)
    mask = exposure > 0
    return ops.divide_no_nan(ops.sum(ops.where(mask, loss, 0.0)),
                             ops.sum(ops.cast(mask, loss.dtype)))


class GameValidation(keras.callbacks.Callback):
    """Use the game-only inference graph for every validation pass."""

    def __init__(self, export, validation, batch_size):
        super().__init__()
        self.predictor = keras.Model(export.input, export.output["total_logit"])
        self.predictor.compile(
            loss=keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0)],
        )
        self.inputs = {name: validation[name] for name in ATTENTION_INPUTS}
        self.labels = validation["home_win"].astype(np.float32)[:, None]
        self.batch_size = batch_size

    def measure(self):
        return self.predictor.evaluate(self.inputs, self.labels, batch_size=self.batch_size,
                                       return_dict=True, verbose=0)

    def on_epoch_end(self, epoch, logs=None):
        result = self.measure()
        logs["val_loss"] = result["loss"]
        logs["val_accuracy"] = result["accuracy"]


def train_candidate(output, train_inputs, train_wins, targets, validation, frozen_ridge,
                    *, seed, weight, epochs, batch_size, learning_rate):
    output.mkdir()
    keras.utils.set_random_seed(seed)
    width = train_inputs["home_weights"].shape[1]
    fit, export = build_ridge_coplay_attention(width, frozen_ridge)
    labels = {"win_logit": train_wins}
    losses = {"win_logit": keras.losses.BinaryCrossentropy(from_logits=True)}
    loss_weights = {"win_logit": 1.0}
    inputs = train_inputs
    if weight > 0:
        joint = build_auxiliary_fit(fit, width)
        inputs = {**train_inputs, "home_lineup": targets["home_lineup"],
                  "away_lineup": targets["away_lineup"]}
        labels["residual_rate"] = targets["labels"]
        losses["residual_rate"] = stint_huber
        loss_weights["residual_rate"] = weight
    else:
        joint = keras.Model(fit.input, {"win_logit": fit.output})
    joint.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses, loss_weights=loss_weights,
        metrics={"win_logit": [keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0)]},
    )
    game_validation = GameValidation(export, validation, batch_size)
    initial_loss = float(game_validation.measure()["loss"])
    weights_file = output / "best.weights.h5"
    joint.save_weights(weights_file)
    keras.utils.set_random_seed(seed)
    history = joint.fit(
        inputs, labels, epochs=epochs, batch_size=batch_size, verbose=2,
        callbacks=[
            game_validation,
            keras.callbacks.ModelCheckpoint(str(weights_file), monitor="val_loss", mode="min",
                                            save_best_only=True, save_weights_only=True,
                                            initial_value_threshold=initial_loss),
            keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=20, min_delta=0.0001),
        ],
    ).history
    checkpoint_epoch = int(np.argmin([initial_loss, *history["val_loss"]]))
    joint.load_weights(weights_file)
    export.save(output / "model.keras")
    saved = keras.saving.load_model(output / "model.keras", compile=False, safe_mode=True)
    assert {tensor.name for tensor in saved.inputs} == set(ATTENTION_INPUTS)
    val = evaluate(saved, validation, output / "predictions-validation.parquet", ATTENTION_INPUTS)
    _write_json(output / "history.json", {
        **history, "initial_validation_loss": initial_loss, "selected_epoch": checkpoint_epoch,
    })
    _plot_loss({"loss": history.get("win_logit_loss", history["loss"]),
                "val_loss": history["val_loss"]}, output)
    summary = {"seed": seed, "weight": weight, "max_epochs": epochs,
               "selected_epoch": checkpoint_epoch, "validation": val}
    _write_json(output / "validation.json", summary)
    return summary


def candidate_path(output, seed, weight):
    return output / f"seed_{seed}" / f"weight_{weight:g}"


def game_errors(predictions):
    winners = predictions["home_win"].to_numpy(dtype=bool)
    logits = predictions["total_logit"].to_numpy(dtype=np.float64)
    correct = (predictions["predicted_winner"].to_numpy() == "home") == winners
    losses = np.logaddexp(0, np.where(winners, -logits, logits))
    return np.column_stack((correct, losses))


def fit_seed(reference, snapshot, output, seed, weights, epoch_limit):
    archive = reference / f"seed_{seed}"
    settings = json.loads((archive / "run/run.json").read_text())
    data_dir = archive / "data"
    if (settings["seed"], settings["split_strategy"], settings["training_seasons"],
            settings["profile_timing"]) != (seed, "shuffled", 9, "opening-fill"):
        raise ValueError(f"Unexpected archive configuration at {archive}")
    if (archive / "run" / settings["data_dir"]).resolve() != data_dir:
        raise ValueError(f"Model and prepared inputs are unpaired at {archive}")
    training, validation = (read_partition(data_dir, split, ATTENTION_INPUTS)
                            for split in ("train", "validation"))
    with np.load(data_dir / "test.npz", allow_pickle=False) as arrays:
        ids = np.concatenate((training["game_id"], validation["game_id"], arrays["game_id"]))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Game IDs must be distinct within and across splits")
    wins = training["home_win"].astype(np.float32)[:, None]
    design = ridge.roster_difference(training)
    offsets, _ = ridge.crossfit_ridge(design, training["margin"], seed)
    scale = ridge.fit_probability_scale(offsets, wins[:, 0])
    frozen = keras.saving.load_model(archive / "run/ridge/model.keras", compile=False, safe_mode=True)
    np.testing.assert_allclose(scale, frozen.get_layer("frozen_ridge").scale, rtol=0, atol=1e-10)
    inputs = {name: training[name] for name in ATTENTION_INPUTS}
    inputs["ridge_offset"] = (scale * offsets)[:, None]
    (output / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
    target_data = None
    if any(weight > 0 for weight in weights):
        target_data, stats = prepare_targets(data_dir, training, snapshot, seed)
        labels, residual_scale = pack_stint_labels(target_data)
        target_data = {**{key: target_data[key] for key in ("home_lineup", "away_lineup")},
                       "labels": labels}
        _write_json(output / f"seed_{seed}" / "targets.json", {**stats, "residual_scale": residual_scale})
        print(f"Seed {seed} · training-only targets {stats}", flush=True)
    epochs = min(settings["epochs"], epoch_limit) if epoch_limit else settings["epochs"]
    for weight in weights:
        directory = candidate_path(output, seed, weight)
        saved = directory / "validation.json"
        if saved.is_file():
            trial = json.loads(saved.read_text())
            if (trial["seed"], trial["weight"], trial["max_epochs"]) != (seed, weight, epochs):
                raise ValueError(f"Existing run has different settings at {directory}")
            continue
        print(f"Seed {seed} · auxiliary weight {weight:g}", flush=True)
        train_candidate(
            directory, inputs, wins, target_data, validation, frozen, seed=seed, weight=weight,
            epochs=epochs, batch_size=settings["batch_size"],
            learning_rate=settings.get("learning_rate", 0.001),
        )


def evaluate_selected(reference, output, seeds, weights):
    dev_by_weight = {
        weight: [json.loads((candidate_path(output, seed, weight) / "validation.json").read_text())
                 for seed in seeds]
        for weight in weights
    }
    mean_dev = {weight: mean(row["validation"]["win_log_loss"] for row in dev_by_weight[weight])
                for weight in weights}
    best_auxiliary = min((weight for weight in weights if weight > 0), key=mean_dev.get)
    _write_json(output / "selection.json", {"mean_validation_log_loss": mean_dev,
                                            "best_auxiliary_weight": best_auxiliary,
                                            "preferred_weight": min(mean_dev, key=mean_dev.get)})

    results, game_ids, changes = [], [], []
    for index, seed in enumerate(seeds):
        archive = reference / f"seed_{seed}"
        test = read_partition(archive / "data", "test", ATTENTION_INPUTS)
        historical = archived_predictions(archive / "run", BASELINE, "test", test)
        record = {"seed": seed, "games": len(test["game_id"]),
                  "archived_hybrid": metrics(historical, test["home_win"])}
        errors = {}
        for label, weight in (("bce_only", 0.0), ("stint_auxiliary", best_auxiliary)):
            directory = candidate_path(output, seed, weight)
            model = keras.saving.load_model(directory / "model.keras", compile=False, safe_mode=True)
            record[label] = {
                **dev_by_weight[weight][index],
                "test": evaluate(model, test, directory / "predictions-test.parquet", ATTENTION_INPUTS),
            }
            errors[label] = game_errors(archived_predictions(directory.parent, directory.name, "test", test))
        changes.append(errors["stint_auxiliary"] - errors["bce_only"])
        game_ids.append(test["game_id"])
        results.append(record)
    paired = np.concatenate(changes)
    summary = {
        "seeds": seeds, "best_auxiliary_weight": best_auxiliary,
        "preferred_weight": min(mean_dev, key=mean_dev.get), "mean_validation_log_loss": mean_dev,
        "mean_test": {
            name: {key: mean(row[name][key] if name == "archived_hybrid" else row[name]["test"][key]
                             for row in results) for key in METRICS}
            for name in ("archived_hybrid", "bce_only", "stint_auxiliary")
        },
        "per_seed": results,
        "paired_test_auxiliary_minus_bce": {
            "winner_accuracy": float(paired[:, 0].mean()),
            "win_log_loss": float(paired[:, 1].mean()),
            "bootstrap": clustered_intervals(np.concatenate(game_ids), paired),
        },
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary["mean_test"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--weights", type=float, nargs="+", default=WEIGHTS)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    reference, snapshot, output = (path.resolve() for path in
                                   (args.reference, args.snapshot, args.output_dir))
    if output.is_relative_to(reference) or output.is_relative_to(snapshot):
        parser.error("Choose an output directory outside the reference archive and snapshot")
    seeds, weights = list(dict.fromkeys(args.seeds)), list(dict.fromkeys(args.weights))
    if any(not np.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("Auxiliary weights must be finite and nonnegative")
    if args.epochs is not None and args.epochs < 1:
        parser.error("Epoch limit must be positive")
    if args.action == "train":
        for seed in seeds:
            fit_seed(reference, snapshot, output, seed, weights, args.epochs)
    else:
        if 0.0 not in weights or not any(weight > 0 for weight in weights):
            parser.error("Evaluation needs a BCE-only control and at least one positive auxiliary weight")
        evaluate_selected(reference, output, seeds, weights)


if __name__ == "__main__":
    main()
