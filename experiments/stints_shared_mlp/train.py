"""Train one matched shared-weight NBA stint scoring experiment."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_attention_regression.data import check_audit_split_separation
from .data import build_vocabulary, check_split_separation, load_split
from .losses import StintObjective
from .metrics import duration_metrics, point_metrics
from .model import build_model
from .trainer import ScoringTrainer


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2"
LOSSES = ("duration_huber", "poisson", "negative_binomial")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_config(config):
    defaults = read_json(EXPERIMENT / "config.json")
    if set(config) - set(defaults):
        raise ValueError(f"Unknown training options: {sorted(set(config) - set(defaults))}")
    values = defaults | config
    for key in ("model_config", "loss_config"):
        if set(config.get(key, {})) - set(defaults[key]):
            raise ValueError(f"Unknown {key} options")
        values[key] = defaults[key] | config.get(key, {})
    if values["loss_name"] not in LOSSES:
        raise ValueError(f"loss_name must be one of {LOSSES}")
    for key in ("epochs", "batch_size", "patience", "threads"):
        if isinstance(values[key], bool) or not isinstance(values[key], int) or values[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(values["seed"], bool) or not isinstance(values["seed"], int) or values["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for key in ("learning_rate", "min_delta"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if values["learning_rate"] <= 0 or values["min_delta"] < 0:
        raise ValueError("Require positive learning_rate and nonnegative min_delta")
    if not isinstance(values["shuffle_each_epoch"], bool):
        raise ValueError("shuffle_each_epoch must be boolean")
    return values


def configure_runtime(seed, threads):
    if keras.backend.backend() != "tensorflow":
        raise ValueError("This experiment requires the TensorFlow Keras backend")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    keras.utils.set_random_seed(seed)


def make_dataset(split, batch_size, *, shuffle=False, seed=42):
    random = np.random.default_rng(seed)

    def batches():
        order = random.permutation(len(split)) if shuffle else np.arange(len(split))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            yield {name: value[indices] for name, value in split.features.items()}, split.target[indices]

    signature = (
        {name: tf.TensorSpec((None, *value.shape[1:]), tf.as_dtype(value.dtype))
         for name, value in split.features.items()},
        tf.TensorSpec((None, 2), tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split) / batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def predict(network, split, batch_size=2024):
    predictions = []
    for start in range(0, len(split), batch_size):
        features = {name: value[start:start + batch_size] for name, value in split.features.items()}
        predictions.append(np.asarray(network(features, training=False)))
    prediction = np.concatenate(predictions)
    if prediction.shape != split.target.shape or not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("Network produced invalid scoring predictions")
    return prediction


def split_metrics(network, objective, split, batch_size, baseline_rates=None):
    prediction = predict(network, split, batch_size)
    terms = {key: [] for key in ("home", "away", "diff", "total")}
    for start in range(0, len(split), batch_size):
        end = start + batch_size
        components = objective.components(split.target[start:end], prediction[start:end],
                                          split.features["minutes"][start:end])
        for key, value in components.items():
            terms[key].append(np.asarray(value))
    result = dict(
        metrics=point_metrics(split.target, prediction),
        duration_buckets=duration_metrics(split.target, prediction, split.features["minutes"]),
        objective={key: float(np.concatenate(values).mean(dtype=np.float64)) for key, values in terms.items()},
    )
    if baseline_rates is not None:
        baseline = split.features["minutes"] * np.asarray(baseline_rates, np.float32)[None, :]
        result["constant_rate_baseline"] = point_metrics(split.target, baseline)
        result["constant_rate_baseline_duration_buckets"] = duration_metrics(
            split.target, baseline, split.features["minutes"])
    return result, prediction


class BestCheckpoint(keras.callbacks.Callback):
    """Save both inference weights and the matching NB dispersion state."""

    def __init__(self, output):
        super().__init__()
        self.output = Path(output)
        self.best = math.inf
        self.best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        value = float(logs["val_joint_mse"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite dev joint MSE")
        if value < self.best:
            self.best, self.best_epoch = value, epoch + 1
            self.model.network.save(self.output / "best.keras")
            write_json(self.output / "objective.json", keras.saving.serialize_keras_object(self.model.objective))
            np.savez(self.output / "objective_weights.npz", *self.model.objective.get_weights())
            write_json(self.output / "best_checkpoint.json", dict(epoch=self.best_epoch, val_joint_mse=value))


def load_objective(output):
    output = Path(output)
    objective = keras.saving.deserialize_keras_object(read_json(output / "objective.json"))
    with np.load(output / "objective_weights.npz", allow_pickle=False) as archive:
        objective.set_weights([archive[f"arr_{index}"] for index in range(len(archive.files))])
    return objective


def run(data_dir, output_dir, config=None):
    config = validate_config(config or {})
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep output separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh output directory")
    configure_runtime(config["seed"], config["threads"])
    summary = read_json(directory / "summary.json")
    manifest = read_json(directory / "feature_manifest.json")
    preprocessing = read_json(directory / "preprocessing.json")
    if (len(manifest["feature_names"]) != config["model_config"]["feature_count"]
            or manifest["feature_names"] != preprocessing["feature_names"]):
        raise ValueError("Feature manifest, normalization and model widths disagree")
    if summary.get("split_policy", "chronological") != "chronological" and config["shuffle_each_epoch"]:
        raise ValueError("Preserve the once-shuffled order; do not reshuffle this prepared dataset")
    # Small identity audits include test, but no test labels/tensors are read for fitting/selection.
    check_audit_split_separation(directory)
    vocabulary = build_vocabulary(directory)
    feature_count = config["model_config"]["feature_count"]
    train, dev = [load_split(directory, name, vocabulary, feature_count) for name in ("train", "dev")]
    check_split_separation(train, dev)
    network = build_model(len(vocabulary) + 1, **config["model_config"])
    initial_weight_hash = hashlib.sha256(b"".join(value.tobytes() for value in network.get_weights())).hexdigest()
    objective = StintObjective(config["loss_name"], **config["loss_config"])
    trainer = ScoringTrainer(network, objective)
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    output.mkdir(parents=True, exist_ok=True)
    total_minutes = float(train.features["minutes"].sum(dtype=np.float64))
    baseline_rates = (train.target.sum(axis=0, dtype=np.float64) / total_minutes).tolist()
    source_files = ["summary.json", "feature_manifest.json", "preprocessing.json",
                    "train.npz", "dev.npz", "train_audit.parquet", "dev_audit.parquet"]
    input_hashes = {}
    for name in source_files:
        with (directory / name).open("rb") as stream:
            input_hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    record = config | dict(
        data_dir=str(directory), split_policy=summary.get("split_policy", "chronological"),
        split_manifest_id=summary.get("split_manifest_id"),
        checkpoint_metric="val_joint_mse", checkpoint_metric_definition="mean of home, away, difference MSE",
        input_sha256=input_hashes, initial_weight_sha256=initial_weight_hash,
        num_players_including_oov=len(vocabulary) + 1, parameter_count=network.count_params(),
        baseline_rates_per_minute=baseline_rates, test_used_during_training=False,
        test_identity_audit_checked=True, training_order="fixed" if not config["shuffle_each_epoch"] else "each_epoch",
        feature_timing=manifest.get("feature_timing"), keras_version=keras.__version__,
        tensorflow_version=tf.__version__,
    )
    record.update({key: summary[key] for key in (
        "stint_policy", "min_stint_seconds_inclusive", "filter_applies_to",
        "source_stints", "retained_stints", "excluded_stints", "parent_counts",
        "parent_split_manifest_id", "parent_input_dir") if key in summary})
    write_json(output / "config.json", record)
    write_json(output / "vocabulary.json", vocabulary)
    write_json(output / "feature_manifest.json", manifest | dict(
        target="home_points, away_points; difference derived as home minus away", target_type="point_counts"))
    shutil.copy2(directory / "preprocessing.json", output / "preprocessing.json")
    with (output / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line + "\n"), expand_nested=True)
    checkpoint = BestCheckpoint(output)
    started = time.monotonic()
    history = trainer.fit(
        make_dataset(train, config["batch_size"], shuffle=config["shuffle_each_epoch"], seed=config["seed"]),
        validation_data=make_dataset(dev, config["batch_size"]),
        epochs=config["epochs"], shuffle=False, verbose=2,
        callbacks=[checkpoint, keras.callbacks.EarlyStopping(
            monitor="val_joint_mse", mode="min", patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output / "history.csv"), keras.callbacks.TerminateOnNaN()],
    )
    if checkpoint.best_epoch is None:
        raise ValueError("No finite checkpoint was produced")
    network = keras.models.load_model(output / "best.keras")
    objective = load_objective(output)
    metrics = dict(loss_name=config["loss_name"], split_policy=record["split_policy"],
                   best_epoch=checkpoint.best_epoch, epochs_completed=len(history.epoch),
                   training_seconds=time.monotonic() - started, test_evaluated=False)
    for name, split in (("train", train), ("dev", dev)):
        result, predictions = split_metrics(network, objective, split, config["batch_size"], baseline_rates)
        metrics[name] = result
        np.savez_compressed(output / f"{name}_predictions.npz", prediction=predictions,
                            target=split.target, minutes=split.features["minutes"],
                            game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str))
    metrics["objective_weights"] = [value.tolist() for value in objective.get_weights()]
    write_json(output / "metrics.json", metrics)
    del train, dev, trainer, network, objective, history
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, split="test"):
    """Evaluate a frozen checkpoint; never fit vocabulary or normalization here."""
    if split not in {"train", "dev", "test"}:
        raise ValueError("Unknown split")
    output = Path(output_dir).resolve()
    config = read_json(output / "config.json")
    configure_runtime(config["seed"], config["threads"])
    vocabulary = read_json(output / "vocabulary.json")
    loaded = load_split(config["data_dir"], split, vocabulary, config["model_config"]["feature_count"])
    network = keras.models.load_model(output / "best.keras")
    objective = load_objective(output)
    result, prediction = split_metrics(network, objective, loaded, config["batch_size"],
                                       config["baseline_rates_per_minute"])
    np.savez_compressed(output / f"{split}_predictions.npz", prediction=prediction,
                        target=loaded.target, minutes=loaded.features["minutes"],
                        game_ids=loaded.game_ids.astype(str), stint_ids=loaded.stint_ids.astype(str))
    metrics = read_json(output / "metrics.json")
    metrics[split] = result
    if split == "test":
        metrics["test_evaluated"] = True
    write_json(output / "metrics.json", metrics)
    del loaded, network, objective
    keras.backend.clear_session()
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss", choices=LOSSES, default="duration_huber")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--evaluate", choices=("train", "dev", "test"))
    for flag in ("epochs", "batch-size", "patience", "seed", "threads"):
        parser.add_argument(f"--{flag}", type=int)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.output_dir, args.evaluate)
        return
    config = read_json(args.config) if args.config else {}
    config["loss_name"] = args.loss
    for key in ("epochs", "batch_size", "patience", "seed", "threads"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    run(args.data_dir, args.output_dir, config)


if __name__ == "__main__":
    main()
