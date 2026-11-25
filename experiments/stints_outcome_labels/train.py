"""Fit one sigmoid outcome model; select on common dev outcome cross-entropy."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_shared_mlp.data import (build_vocabulary, load_split,
    check_split_separation, check_audit_split_separation)
from experiments.stints_shared_mlp.train import configure_runtime, read_json, write_json
from .model import build_model
from .targets import make_targets
from .trainer import OutcomeTrainer
from .metrics import score_metrics, calibration, duration_metrics


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
LABELS = ("soft", "outcome")
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2_min60"


def validate_config(config=None):
    defaults = read_json(EXPERIMENT / "config.json")
    config = dict(config or {})
    if set(config) - set(defaults):
        raise ValueError("Unknown training configuration keys")
    values = defaults | config
    if set(config.get("model_config", {})) - set(defaults["model_config"]):
        raise ValueError("Unknown model configuration keys")
    values["model_config"] = defaults["model_config"] | config.get("model_config", {})
    if values["label_kind"] not in LABELS:
        raise ValueError(f"label_kind must be one of {LABELS}")
    for key in ("epochs", "batch_size", "patience", "threads", "seed"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate", "min_delta"):
        value = values[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 or (key == "learning_rate" and value == 0)):
            raise ValueError(f"Invalid {key}")
    return values


def make_dataset(split, label_kind, batch_size):
    labels = dict(training=make_targets(split.target, split.features["minutes"], label_kind),
                  outcome=make_targets(split.target, split.features["minutes"], "outcome"))

    def batches():
        for start in range(0, len(split), batch_size):
            end = start + batch_size
            yield ({key: value[start:end] for key, value in split.features.items()},
                   {key: value[start:end] for key, value in labels.items()})

    signature = ({key: tf.TensorSpec((None, *value.shape[1:]), tf.as_dtype(value.dtype))
                  for key, value in split.features.items()},
                 {key: tf.TensorSpec((None, 1), tf.float32) for key in labels})
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split) / batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def predict(network, split, batch_size=2024, *, identity_mode="normal", permutation=None):
    result = []
    for start in range(0, len(split), batch_size):
        features = {key: value[start:start + batch_size] for key, value in split.features.items()}
        if identity_mode == "zero":
            features.update({key: np.zeros_like(features[key]) for key in ("home_ids", "away_ids")})
        elif identity_mode == "shuffle":
            if permutation is None:
                raise ValueError("Identity permutation is required")
            features.update({key: permutation[features[key]] for key in ("home_ids", "away_ids")})
        elif identity_mode != "normal":
            raise ValueError("Unknown identity perturbation")
        result.append(np.asarray(network(features, training=False)))
    scores = np.concatenate(result)
    if scores.shape != (len(split), 1) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid model outcome scores")
    return scores


def evaluate_split(network, split, config, baseline_score):
    scores = predict(network, split, config["batch_size"])
    return dict(metrics=score_metrics(split.target, scores),
                baseline=score_metrics(split.target, np.full((len(split), 1), baseline_score)),
                calibration=calibration(split.target, scores),
                duration_buckets=duration_metrics(split.target, scores, split.features["minutes"])), scores


def save_predictions(output, split, scores):
    np.savez_compressed(Path(output) / f"{split.split}_predictions.npz", score=scores,
        outcome=make_targets(split.target, split.features["minutes"], "outcome"),
        points=split.target, minutes=split.features["minutes"],
        game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str))


class BestCheckpoint(keras.callbacks.Callback):
    def __init__(self, output):
        super().__init__()
        self.output = Path(output)
        self.best = math.inf
        self.best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        value = float(logs["val_outcome_bce"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite common dev cross-entropy")
        if value < self.best:
            self.best, self.best_epoch = value, epoch + 1
            self.model.network.save(self.output / "best.keras")
            write_json(self.output / "best_checkpoint.json", dict(epoch=self.best_epoch, val_outcome_bce=value))


def run(data_dir, output_dir, config=None):
    config = validate_config(config)
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep output separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh run directory")
    configure_runtime(config["seed"], config["threads"])
    summary, manifest, preprocessing = [read_json(directory / name) for name in (
        "summary.json", "feature_manifest.json", "preprocessing.json")]
    if (summary.get("stint_policy") != "duration_gte"
            or summary.get("min_stint_seconds_inclusive") != 60):
        raise ValueError("This matched experiment requires the inclusive 60-second cohort")
    if (len(manifest["feature_names"]) != config["model_config"]["feature_count"]
            or manifest["feature_names"] != preprocessing["feature_names"]):
        raise ValueError("Feature definitions and saved normalization disagree")
    check_audit_split_separation(directory)
    vocabulary = build_vocabulary(directory)
    train, dev = [load_split(directory, name, vocabulary, config["model_config"]["feature_count"])
                  for name in ("train", "dev")]
    check_split_separation(train, dev)
    network = build_model(len(vocabulary) + 1, **config["model_config"])
    initial_weights = network.get_weights()
    initial_hash = hashlib.sha256(b"".join(weight.tobytes() for weight in initial_weights)).hexdigest()
    baseline_score = float(make_targets(train.target, train.features["minutes"], "outcome").mean(dtype=np.float64))
    trainer = OutcomeTrainer(network, config["label_kind"])
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    output.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    for name in ("summary.json", "feature_manifest.json", "preprocessing.json", "train.npz", "dev.npz",
                 "train_audit.parquet", "dev_audit.parquet"):
        with (directory / name).open("rb") as stream:
            source_hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    record = config | dict(data_dir=str(directory), split_policy=summary.get("split_policy", "chronological"),
        split_manifest_id=summary.get("split_manifest_id"), initial_weight_sha256=initial_hash,
        parameter_count=network.count_params(), num_players_including_oov=len(vocabulary) + 1,
        checkpoint_metric="val_outcome_bce", baseline_score=baseline_score,
        target_interpretation="expected home outcome credit; ties count one half; not outright win probability",
        soft_label_coefficients=dict(a=1., b=1., c=1.), duration_units="minutes",
        training_order="fixed", input_sha256=source_hashes, feature_timing=manifest.get("feature_timing"),
        min_stint_seconds_inclusive=60, test_used_during_training=False,
        keras_version=keras.__version__, tensorflow_version=tf.__version__)
    write_json(output / "config.json", record)
    write_json(output / "vocabulary.json", vocabulary)
    np.save(output / "initial_embeddings.npy", network.get_layer("player_embeddings").get_weights()[0], allow_pickle=False)
    shutil.copy2(directory / "preprocessing.json", output / "preprocessing.json")
    write_json(output / "feature_manifest.json", manifest | dict(target=record["target_interpretation"]))
    with (output / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line + "\n"), expand_nested=True)
    checkpoint = BestCheckpoint(output)
    started = time.monotonic()
    history = trainer.fit(make_dataset(train, config["label_kind"], config["batch_size"]),
        validation_data=make_dataset(dev, config["label_kind"], config["batch_size"]),
        epochs=config["epochs"], verbose=2, shuffle=False,
        callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce", mode="min",
            patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output / "history.csv"), keras.callbacks.TerminateOnNaN()])
    if checkpoint.best_epoch is None:
        raise ValueError("No finite checkpoint was produced")
    network = keras.models.load_model(output / "best.keras")
    metrics = dict(label_kind=config["label_kind"], split_policy=record["split_policy"],
        best_epoch=checkpoint.best_epoch, epochs_completed=len(history.epoch),
        training_seconds=time.monotonic() - started, test_evaluated=False)
    for name, split in (("train", train), ("dev", dev)):
        result, scores = evaluate_split(network, split, config, baseline_score)
        metrics[name] = result
        save_predictions(output, split, scores)
    write_json(output / "metrics.json", metrics)
    del train, dev, network, trainer, history, initial_weights
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, split="test"):
    if split not in {"train", "dev", "test"}:
        raise ValueError("Invalid evaluation split")
    output = Path(output_dir).resolve()
    config = read_json(output / "config.json")
    configure_runtime(config["seed"], config["threads"])
    vocabulary = read_json(output / "vocabulary.json")
    loaded = load_split(config["data_dir"], split, vocabulary, config["model_config"]["feature_count"])
    network = keras.models.load_model(output / "best.keras")
    result, scores = evaluate_split(network, loaded, config, config["baseline_score"])
    save_predictions(output, loaded, scores)
    metrics = read_json(output / "metrics.json")
    metrics[split] = result
    if split == "test":
        metrics["test_evaluated"] = True
    write_json(output / "metrics.json", metrics)
    del loaded, network
    keras.backend.clear_session()
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-kind", choices=LABELS, default="outcome")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--evaluate", choices=("train", "dev", "test"))
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.output_dir, args.evaluate)
    else:
        run(args.data_dir, args.output_dir, dict(label_kind=args.label_kind, epochs=args.epochs))


if __name__ == "__main__":
    main()
