"""Train the Keras stint regressor; select checkpoints using unweighted dev MSE."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from .data import DEFAULT_DATA_DIR, RANDOM_SPLIT_POLICIES, check_split_separation, load_split
from .losses import stint_weights, validate_loss_config
from .model import build_model
from .trainer import StintTrainer

EXPERIMENT = Path(__file__).resolve().parent
TARGET = "home points minus away points during the stint"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_config(config):
    defaults = read_json(EXPERIMENT / "config.json")
    if set(config) - set(defaults):
        raise ValueError(f"Unknown training options: {sorted(set(config) - set(defaults))}")
    values = defaults | config
    values["model_config"] = defaults["model_config"] | config.get("model_config", {})
    values["loss_config"] = validate_loss_config(defaults["loss_config"] | config.get("loss_config", {}))
    for key in ("epochs", "batch_size", "patience", "threads"):
        if isinstance(values[key], bool) or not isinstance(values[key], int) or values[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(values["seed"], bool) or not isinstance(values["seed"], int) or values["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    shuffle_seed = values["shuffle_seed"]
    if shuffle_seed is not None and (isinstance(shuffle_seed, bool)
                                     or not isinstance(shuffle_seed, int) or shuffle_seed < 0):
        raise ValueError("shuffle_seed must be a nonnegative integer or null")
    if not isinstance(values["shuffle_each_epoch"], bool):
        raise ValueError("shuffle_each_epoch must be a boolean")
    for key in ("learning_rate", "min_delta"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if values["learning_rate"] <= 0 or values["min_delta"] < 0:
        raise ValueError("learning_rate must be positive and min_delta nonnegative")
    return values


def configure_runtime(seed, threads):
    if keras.backend.backend() != "tensorflow":
        raise ValueError("This experiment's training wrapper requires KERAS_BACKEND=tensorflow")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # TensorFlow fixes these settings after its first operation in a notebook.
        pass
    keras.utils.set_random_seed(seed)


def make_dataset(split, batch_size, *, shuffle=False, seed=42):
    """Stream small batches from the loaded arrays without copying them into TF."""
    random = np.random.default_rng(seed)

    def batches():
        order = random.permutation(len(split)) if shuffle else np.arange(len(split))
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            features = {key: value[index] for key, value in split.features.items()}
            targets = {"margin": split.target[index]}
            targets.update({key: value[index] for key, value in split.metadata.items()})
            yield features, targets

    signature = (
        {key: tf.TensorSpec((None, *value.shape[1:]), tf.float32)
         for key, value in split.features.items()},
        {"margin": tf.TensorSpec((None, 1), tf.float32),
         **{key: tf.TensorSpec((None,), tf.float32) for key in split.metadata}},
    )
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split) / batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def predict_points(network, split, batch_size=256):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    predictions = []
    for start in range(0, len(split), batch_size):
        features = {key: value[start:start + batch_size] for key, value in split.features.items()}
        predictions.append(np.asarray(network(features, training=False)).reshape(-1))
    values = np.concatenate(predictions)
    if values.shape != (len(split),) or not np.isfinite(values).all():
        raise ValueError("Network produced invalid point predictions")
    return values


def regression_metrics(prediction, split, loss_config):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    target = split.target.reshape(-1).astype(float)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Predictions must be finite and aligned with targets")
    errors = prediction - target
    weights = np.asarray(stint_weights(split.metadata, **loss_config), dtype=float)
    mse = float(np.mean(np.square(errors)))
    return dict(examples=len(target), mse=mse, rmse=math.sqrt(mse),
                mae=float(np.mean(np.abs(errors))),
                weighted_mse=float(np.sum(weights * np.square(errors)) / weights.sum()))


class BestCheckpoint(keras.callbacks.Callback):
    """Save the inference network, excluding the metadata-only training wrapper."""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.best = math.inf
        self.best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        value = float(logs["val_mse"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite validation MSE")
        if value < self.best:
            self.best, self.best_epoch = value, epoch + 1
            self.model.network.save(self.path)


def run(directory, output, config):
    config = validate_config(config)
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep experiment output separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    data_summary = read_json(directory / "summary.json")
    if data_summary.get("split_policy") in RANDOM_SPLIT_POLICIES and config["shuffle_each_epoch"]:
        raise ValueError("The once-shuffled dataset requires --no-shuffle-each-epoch to preserve its fixed order")
    configure_runtime(config["seed"], config["threads"])
    feature_count = config["model_config"]["feature_count"]
    context_args = {"use_context": True} if config["model_config"].get("use_context", False) else {}
    train, dev = [load_split(directory, name, feature_count, **context_args) for name in ("train", "dev")]
    check_split_separation(train, dev)
    manifest = read_json(directory / "feature_manifest.json")
    preprocessing = read_json(directory / "preprocessing.json")
    names = manifest["feature_names"]
    if (len(names) != feature_count or len(set(names)) != feature_count
            or preprocessing.get("feature_names") != names):
        raise ValueError("Prepared feature names must match the model and preprocessing")

    network = build_model(**config["model_config"])
    trainer = StintTrainer(network, config["loss_config"])
    trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                    jit_compile=False)
    output.mkdir(parents=True, exist_ok=True)
    regression_manifest = dict(manifest, source_target=manifest.get("target"),
                               target=TARGET, target_type="point_difference")
    if context_args:
        regression_manifest["context_feature_names"] = ["starting_home_margin_div_20", "elapsed_game_minutes_div_48"]
    write_json(output / "feature_manifest.json", regression_manifest)
    shutil.copy2(directory / "preprocessing.json", output / "preprocessing.json")
    provenance = {name: digest(directory / name) for name in (
        "train.npz", "dev.npz", "train_audit.parquet", "dev_audit.parquet",
        "summary.json", "feature_manifest.json", "preprocessing.json")}
    train_mean = float(train.target.astype(np.float64).mean())
    shuffle_seed = config["seed"] if config["shuffle_seed"] is None else config["shuffle_seed"]
    record = dict(config, data_dir=str(directory), target=TARGET,
                  objective="point_difference", parameter_count=network.count_params(),
                  cleaning_version=manifest.get("cleaning_version", "legacy"),
                  input_sha256=provenance, train_mean=train_mean,
                  checkpoint_metric="val_mse", loss="normalized weighted MSE",
                  training_shuffle_seed=shuffle_seed if config["shuffle_each_epoch"] else None,
                  training_rows_shuffled_each_epoch=config["shuffle_each_epoch"],
                  training_shuffle_mode="each_epoch" if config["shuffle_each_epoch"] else "preserve_input_order",
                  split_policy=data_summary.get("split_policy", "chronological"),
                  split_manifest_id=data_summary.get("split_manifest_id"),
                  backend=keras.backend.backend(), keras_version=keras.__version__,
                  tensorflow_version=tf.__version__, test_used_during_training=False)
    record.update({key: data_summary[key] for key in ("split_seed", "shuffle_once", "training_order",
                   "stint_policy", "min_stint_seconds_inclusive", "filter_applies_to", "parent_split_manifest_id")
                   if key in data_summary})
    write_json(output / "config.json", record)
    with (output / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line + "\n"), expand_nested=True)

    checkpoint = BestCheckpoint(output / "best.keras")
    callbacks = [
        checkpoint,
        keras.callbacks.EarlyStopping(monitor="val_mse", mode="min", patience=config["patience"],
                                      min_delta=config["min_delta"]),
        keras.callbacks.CSVLogger(output / "history.csv"),
        keras.callbacks.TerminateOnNaN(),
    ]
    trainer.fit(make_dataset(train, config["batch_size"], shuffle=config["shuffle_each_epoch"], seed=shuffle_seed),
                validation_data=make_dataset(dev, config["batch_size"]),
                epochs=config["epochs"], callbacks=callbacks, shuffle=False, verbose=2)
    if checkpoint.best_epoch is None:
        raise ValueError("Training did not produce a finite validation checkpoint")
    selected = keras.models.load_model(output / "best.keras", compile=False)
    result = dict(best_epoch=checkpoint.best_epoch, checkpoint_metric="val_mse",
                  test_evaluated=False,
                  home_advantage=float(np.asarray(selected.get_layer("home_advantage").advantage)))
    if config["model_config"].get("use_context", False):
        result["context_coefficients"] = {
            name: float(value) for name, value in zip(
                ("starting_margin", "margin_times_elapsed", "lineup_times_elapsed"),
                np.asarray(selected.get_layer("starting_context").coefficients))}
    for name, split in (("train", train), ("dev", dev)):
        result[name] = dict(
            model=regression_metrics(predict_points(selected, split, config["batch_size"]), split,
                                     config["loss_config"]),
            constant_baseline=regression_metrics(np.full(len(split), train_mean), split,
                                                 config["loss_config"]),
        )
    write_json(output / "metrics.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config.json")
    for name in ("epochs", "batch_size", "patience", "seed", "shuffle_seed", "threads"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--short-stint-weight", type=float)
    parser.add_argument("--garbage-time-weight", type=float)
    parser.add_argument("--home-advantage-init", type=float)
    parser.add_argument("--use-context", action="store_true", help="Add starting score and clock inputs")
    parser.add_argument("--shuffle-each-epoch", action=argparse.BooleanOptionalAction, default=None,
                        help="Reshuffle training rows every epoch; --no-shuffle-each-epoch preserves archive order")
    args = parser.parse_args()
    config = read_json(args.config)
    for key in ("epochs", "batch_size", "patience", "seed", "shuffle_seed", "shuffle_each_epoch", "threads", "learning_rate"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config.setdefault("loss_config", {})
    for key in ("short_stint_weight", "garbage_time_weight"):
        if getattr(args, key) is not None:
            config["loss_config"][key] = getattr(args, key)
    if args.home_advantage_init is not None:
        config.setdefault("model_config", {})["home_advantage_init"] = args.home_advantage_init
    if args.use_context:
        config.setdefault("model_config", {})["use_context"] = True
    run(args.data_dir, args.output_dir, config)


if __name__ == "__main__":
    main()
