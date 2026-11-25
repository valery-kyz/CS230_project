"""Fit duration-integrated actual-lineup models; freeze before test evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import json
import math
import multiprocessing
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/five_minute_windows_matplotlib")

import numpy as np

from .data import DEFAULT_DATA_DIR, check_split_separation, load_split
from experiments.stints_five_minute_windows.metrics import regression_metrics, game_bootstrap_improvement
from experiments.stints_five_minute_windows.train import (
    configure, read, write, digest, predict, save_predictions, freeze, check_hashes,
)


EXPERIMENT = Path(__file__).resolve().parent
VARIANTS = ("linear", "attention", "linear_encoder", "attention_residual")
DEFAULTS = dict(epochs=40, patience=8, min_delta=0.0001, batch_size=128,
                learning_rate=0.001, seed=42, threads=3)


def dataset(split, batch_size, order=None):
    import tensorflow as tf
    order = np.arange(len(split)) if order is None else np.asarray(order)
    if len(order) != len(split) or not np.array_equal(np.sort(order), np.arange(len(split))):
        raise ValueError("Batch order must cover each window exactly once")

    def batches():
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            yield split.features(index), split.margin[index, None]

    f = split.profiles.shape[1]
    signature = ({"home": tf.TensorSpec((None, None, 5, f), tf.float32),
                  "away": tf.TensorSpec((None, None, 5, f), tf.float32),
                  "duration_weights": tf.TensorSpec((None, None), tf.float32),
                  "context": tf.TensorSpec((None, 2), tf.float32)},
                 tf.TensorSpec((None, 1), tf.float32))
    values = tf.data.Dataset.from_generator(batches, output_signature=signature)
    values = values.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split) / batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return values.with_options(options).prefetch(1)


def fit_one(task):
    import keras
    from .model import build_model
    directory, folder, variant, settings, smoke = task
    directory, folder = Path(directory), Path(folder)
    configure(settings["seed"], settings["threads"])
    train = load_split(directory, "train", limit=256 if smoke else None)
    dev = load_split(directory, "dev", profiles=train.profiles, limit=128 if smoke else None)
    check_split_separation(train, dev)
    folder.mkdir(parents=True, exist_ok=False)
    train_mean = float(train.margin.astype(float).mean())
    network = build_model(variant, feature_count=train.profiles.shape[1], home_advantage_init=train_mean)
    network.compile(optimizer=keras.optimizers.Adam(settings["learning_rate"]), loss="mse",
                    metrics=[keras.metrics.MeanSquaredError(name="mse"),
                             keras.metrics.MeanAbsoluteError(name="mae")], jit_compile=False)
    order = np.random.default_rng(settings["seed"]).permutation(len(train))
    np.save(folder / "training_order.npy", order, allow_pickle=False)
    config = dict(variant=variant, settings=settings, data_dir=str(directory.resolve()),
                  parameter_count=network.count_params(), train_mean=train_mean,
                  target="home-minus-away five-minute points conditional on observed on-court lineups and durations",
                  input_policy="Every actual 5v5 matchup, weighted by overlap_seconds/300; only window-start score/clock",
                  forecast_requires_projected_rotations=True,
                  checkpoint_metric="val_mse", training_window_shuffle="once; fixed order every epoch",
                  test_used_during_training=False, smoke_test_only=smoke)
    write(folder / "config.json", config)
    with (folder / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line + "\n"), expand_nested=True)
    callbacks = [keras.callbacks.ModelCheckpoint(folder / "best.keras", monitor="val_mse", mode="min", save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor="val_mse", mode="min", patience=settings["patience"],
                                                min_delta=settings["min_delta"]),
                 keras.callbacks.CSVLogger(folder / "history.csv"), keras.callbacks.TerminateOnNaN()]
    with (folder / "training.log").open("w") as stream, contextlib.redirect_stdout(stream):
        history = network.fit(dataset(train, settings["batch_size"], order),
                              validation_data=dataset(dev, settings["batch_size"]),
                              epochs=2 if smoke else settings["epochs"], callbacks=callbacks, shuffle=False, verbose=2)
    if not all(np.isfinite(values).all() for values in history.history.values()):
        raise ValueError("Training produced nonfinite metrics")
    selected = keras.models.load_model(folder / "best.keras", compile=False)
    result = dict(variant=variant, parameter_count=network.count_params(),
                  best_epoch=int(np.argmin(history.history["val_mse"])) + 1,
                  epochs_completed=len(history.history["val_mse"]), test_evaluated=False,
                  test_used_during_training=False)
    for split in (train, dev):
        prediction = predict(selected, split, settings["batch_size"])
        save_predictions(folder, split, prediction)
        result[split.name] = regression_metrics(prediction, split.margin, split.game_ids, constant=train_mean)
    write(folder / "metrics.json", result)
    return result


def run(directory, output, *, variants=VARIANTS, workers=3, settings=None, smoke=False):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    settings = DEFAULTS | dict(settings or {})
    if (not variants or len(variants) != len(set(variants)) or not set(variants) <= set(VARIANTS)
            or workers < 1 or settings["epochs"] < 1 or settings["batch_size"] < 1
            or settings["patience"] < 1 or settings["threads"] < 1 or settings["learning_rate"] <= 0):
        raise ValueError("Invalid training settings or variants")
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep training output separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    # Hash execution dependencies explicitly. The independent verifier is a
    # separate audit tool and is not imported by model fitting or reporting.
    local_modules = ("train.py", "data.py", "model.py", "report.py", "prepare.py")
    shared = EXPERIMENT.parent / "stints_attention_regression"
    parent = EXPERIMENT.parent / "stints_five_minute_windows"
    parent_modules = ("train.py", "data.py", "model.py", "linear_encoder.py", "residual_readout.py", "metrics.py")
    source_files = [*(EXPERIMENT / name for name in local_modules), *shared.glob("*.py"),
                    *(parent / name for name in parent_modules)]
    sources = {str(path.resolve()): digest(path) for path in source_files}
    input_names = ("profiles.npy", "segments.npz", "train.npz", "dev.npz", "test.npz", "feature_manifest.json",
                   "preprocessing.json", "split_manifest.json", "build_report.json")
    inputs = {str(directory / name): digest(directory / name) for name in input_names}
    write(output / "experiment_manifest.json", dict(settings=settings, variants=list(variants), workers=workers,
          data_dir=str(directory), source_sha256=sources, input_sha256=inputs, smoke_test_only=smoke))
    tasks = [(directory, output / variant, variant, settings, smoke) for variant in variants]
    completed = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(fit_one, task): task[2] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            print(json.dumps(dict(completed=result["variant"], best_epoch=result["best_epoch"],
                                  dev_mse=result["dev"]["mse"])), flush=True)
    completed.sort(key=lambda item: variants.index(item["variant"]))
    if not smoke:
        frozen = freeze(output, variants)
        check_hashes(frozen)
        import keras
        from . import model as _model_registration
        configure(settings["seed"], settings["threads"])
        train, dev, test = [load_split(directory, name) for name in ("train", "dev", "test")]
        check_split_separation(train, dev, test)
        for row in completed:
            folder = output / row["variant"]
            network = keras.models.load_model(folder / "best.keras", compile=False)
            prediction = predict(network, test, settings["batch_size"])
            constant = read(folder / "config.json")["train_mean"]
            measured = regression_metrics(prediction, test.margin, test.game_ids, constant=constant)
            measured["game_bootstrap"] = game_bootstrap_improvement(prediction, test.margin, test.game_ids,
                                                                     constant, seed=settings["seed"])
            save_predictions(folder, test, prediction)
            write(folder / "test_metrics.json", measured)
            row["test"], row["test_evaluated"] = measured, True
        check_hashes(frozen)
        # Keep the original train/dev-only metrics file immutable; the combined
        # metrics are available in summary.json and each test_metrics.json.
    check_hashes(inputs)
    check_hashes(sources)
    summary = dict(models=completed, settings=settings, data_dir=str(directory),
                   data_protocol=read(directory / "build_report.json"),
                   task="conditional_on_observed_rotations", test_evaluated=not smoke,
                   smoke_test_only=smoke, source_and_input_hashes_verified=True,
                   frozen_artifacts_verified=not smoke)
    write(output / "summary.json", summary)
    if not smoke:
        from .report import write_report
        write_report(output)
    print(json.dumps(dict(output=str(output), test_evaluated=not smoke)), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "outputs" / "seed_42")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    for key in ("epochs", "patience", "batch_size", "seed", "threads"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in DEFAULTS if getattr(args, key, None) is not None}
    run(args.data_dir, args.output_dir, variants=tuple(args.variants), workers=args.workers,
        settings=settings, smoke=args.smoke)


if __name__ == "__main__":
    main()
