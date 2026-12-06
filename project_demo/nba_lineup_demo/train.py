"""Fit the ridge baseline and both Keras attention models."""

import json
import os
from pathlib import Path

import keras
import numpy as np

from . import MODEL_IDS, configure_demo_threads
from .data.profiles import load_feature_plan
from .models import coplay, ridge
from .seasons import PROFILE_SEASON_BY_GAME

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001


def _read_partition(data_dir, split):
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as file:
        return {name: file[name] for name in file.files}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_bundle(model, directory, schema, preprocessor):
    model.save(directory / "model.keras")
    _write_json(directory / "schema.json", schema)
    _write_json(directory / "preprocessing.json", preprocessor)


def _plot_loss(history, directory):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
    ax.plot(epochs, history["loss"], label="Training")
    ax.plot(epochs, history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Win log loss")
    ax.legend()
    fig.savefig(directory / "loss.png", dpi=160)
    plt.close(fig)


def _fit_attention(model, train_inputs, validation_inputs, train_wins, val_wins,
                   directory, epochs, debug, profile_batch, include_initial, *, learning_rate, batch_size,
                   monitor_prediction_loss=False):
    # Select the validation loss used for checkpointing.
    metrics = [keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0)]
    loss_metric = "win_log_loss" if monitor_prediction_loss else "loss"
    if monitor_prediction_loss:
        metrics.append(keras.metrics.BinaryCrossentropy(name=loss_metric, from_logits=True))
    monitor = "val_" + loss_metric

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=metrics,
        run_eagerly=debug,
    )

    # Optionally keep the initial model as a candidate checkpoint.
    weights = directory / "best.weights.h5"
    initial_loss = None
    if include_initial:
        initial_loss = float(model.evaluate(
            validation_inputs, val_wins, batch_size=batch_size, return_dict=True, verbose=0
        )[loss_metric])
        model.save_weights(weights)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(weights), monitor=monitor, mode="min", save_best_only=True,
            save_weights_only=True, initial_value_threshold=initial_loss,
        ),
        keras.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=20, min_delta=0.0001),
        keras.callbacks.TensorBoard(
            log_dir=str(directory / "logs"), histogram_freq=int(debug), write_graph=False,
            profile_batch=profile_batch if profile_batch else 0,
        ),
    ]

    if debug:
        for split in (train_inputs, validation_inputs):
            for name, values in split.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite training input: {name}")
        callbacks.append(keras.callbacks.TerminateOnNaN(raise_error=True))

    history = model.fit(
        train_inputs, train_wins, validation_data=(validation_inputs, val_wins),
        epochs=epochs, batch_size=batch_size, validation_batch_size=batch_size, callbacks=callbacks, verbose=2,
    ).history

    if monitor_prediction_loss:
        # Keep exported loss curves comparable across fits. The optimizer minimized BCE plus penalties.
        history["objective"] = history["loss"]
        history["val_objective"] = history["val_loss"]
        history["loss"] = history.pop(loss_metric)
        history["val_loss"] = history.pop(monitor)

    # Restore the epoch with the lowest recorded validation loss.
    model.load_weights(weights)
    recorded = {index: float(loss) for index, loss in enumerate(history["val_loss"], 1)}
    if include_initial:
        recorded = {0: initial_loss, **recorded}
    selected = min(recorded, key=recorded.get)

    _write_json(directory / "history.json", {
        **history, "initial_validation_loss": initial_loss, "selected_epoch": selected,
    })
    _plot_loss(history, directory)
    return selected


def train(data_dir, output_dir, model="all", epochs=150, debug=False, profile_batch=None, *,
          learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE):
    if epochs < 1:
        raise ValueError("--epochs must be positive")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("--batch-size must be a positive integer")
    if profile_batch and (not debug or not 1 <= profile_batch[0] <= profile_batch[1]):
        raise ValueError("--profile-batch needs --debug and an increasing positive batch range")
    if model not in ("all", *MODEL_IDS):
        raise ValueError(f"Unknown model: {model}")

    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    output_error = f"Training output directory must be empty; choose a new directory: {output_dir}"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(output_error)

    # Load inputs; keep the training and validation labels separate.
    intra_op_threads = configure_demo_threads()
    manifest = json.loads((data_dir / "manifest.json").read_text())
    seed = manifest.get("split_settings", {}).get("seed", SEED)
    if manifest["acquisition_gaps"]:
        raise ValueError("The prepared assignment has unresolved acquisition gaps")

    preprocessor = json.loads((data_dir / "preprocessing.json").read_text())
    width = manifest["roster_width"]
    training = _read_partition(data_dir, "train")
    validation = _read_partition(data_dir, "validation")
    train_wins = training["home_win"].astype(np.float32)[:, None]
    val_wins = validation["home_win"].astype(np.float32)[:, None]

    selected = MODEL_IDS if model == "all" else (model,)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / "run.json"

    # Claim the directory before fitting so two runs cannot share it.
    marker = output_dir / ".training"
    try:
        marker.touch(exist_ok=False)
    except FileExistsError as error:
        raise ValueError(output_error) from error
    if any(path != marker for path in output_dir.iterdir()):
        marker.unlink()
        raise ValueError(output_error)

    keras.utils.set_random_seed(seed)

    # Fit Ridge and obtain out-of-fold scores for the hybrid's training offsets.
    if "ridge" in selected or "ridge_coplay_attention" in selected:
        design = ridge.roster_difference(training)
        out_of_fold, _ = ridge.crossfit_ridge(design, training["margin"], seed=seed)
        scale = ridge.fit_probability_scale(out_of_fold, train_wins[:, 0])
        coefficients, intercept = ridge.fit_ridge(design, training["margin"])
        ridge_model = ridge.build_ridge(width, coefficients, intercept, scale)

    selected_epochs = {}
    feature_plan = load_feature_plan()

    for model_id in selected:
        directory = output_dir / model_id
        directory.mkdir(exist_ok=True)

        if model_id == "ridge":
            exported = ridge_model
        else:
            keras.utils.set_random_seed(seed)
            train_inputs = {key: training[key] for key in coplay.ATTENTION_INPUTS}
            validation_inputs = {key: validation[key] for key in coplay.ATTENTION_INPUTS}
            hybrid = model_id == "ridge_coplay_attention"

            if hybrid:
                fitting, exported = coplay.build_ridge_coplay_attention(width, ridge_model)
                train_inputs["ridge_offset"] = scale * out_of_fold[:, None]
                base_inputs = {key: validation[key] for key in ridge.CORE_INPUTS}
                validation_inputs["ridge_offset"] = np.asarray(ridge_model(base_inputs)["logit"])
            else:
                frequency = float(train_wins.mean())
                if not 0 < frequency < 1:
                    raise ValueError("Co-play training needs both winner classes")
                fitting, exported = coplay.build_coplay_attention(width, np.log(frequency / (1 - frequency)))

            selected_epochs[model_id] = _fit_attention(
                fitting, train_inputs, validation_inputs, train_wins, val_wins, directory,
                epochs, debug, tuple(profile_batch) if profile_batch else None, hybrid,
                learning_rate=learning_rate, batch_size=batch_size,
            )

        # Save the model with the metadata needed to prepare future inputs.
        schema = {
            "model_id": model_id,
            "roster_width": width,
            "input_shapes": {tensor.name: list(tensor.shape[1:]) for tensor in exported.inputs},
            "profile_season_by_game": PROFILE_SEASON_BY_GAME,
            "feature_plan": feature_plan,
            "profile_feature_descriptors": manifest["profile_feature_descriptors"],
        }
        if "profile_timing" in manifest:
            schema["profile_timing"] = manifest["profile_timing"]
        save_bundle(exported, directory, schema, preprocessor)

    run = {
        "model_ids": list(selected),
        "data_dir": os.path.relpath(data_dir, output_dir),
        "split_strategy": manifest["split_strategy"],
        "source": manifest["source"],
        "raw_directory": manifest["raw_directory"],
        "exclusions": manifest["exclusions"],
        "seed": seed,
        "tensorflow_intra_op_threads": intra_op_threads,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "debug": debug,
        "profile_batch": profile_batch,
        "selected_epochs": selected_epochs,
    }
    run.update({key: manifest[key] for key in ("profile_timing", "training_seasons") if key in manifest})
    _write_json(run_path, run)
    marker.unlink()

    return run
