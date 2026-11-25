"""Train controlled outcome variants on cached, validated prepared partitions."""
from __future__ import annotations

from dataclasses import replace
import gc
import hashlib
import math
from pathlib import Path
import shutil
import time

import keras
import numpy as np

from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.targets import make_targets
from experiments.stints_outcome_labels.trainer import OutcomeTrainer
from experiments.stints_outcome_labels.metrics import score_metrics
from . import data
from .model import build_model


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2_min60"
MODEL_DEFAULTS = dict(feature_count=507, player_embedding_dim=8, encoder_hidden_dim=64,
    pooled_dim=32, scorer_hidden_dim=32, embedding_l2=1e-4, context_dim=6, additive_l2=1e-4)
DEFAULTS = dict(epochs=100, batch_size=2024, learning_rate=.001, patience=12,
    min_delta=.0001, seed=42, threads=4, label_kind="outcome", experiment_name="baseline",
    stage="regularization", variant="mlp", identity_disabled=False, parent_experiment=None,
    model_config=MODEL_DEFAULTS)


def validate_config(config=None):
    config = dict(config or {})
    if set(config) - set(DEFAULTS):
        raise ValueError("Unknown improvement configuration keys")
    result = DEFAULTS | config
    if set(config.get("model_config", {})) - set(MODEL_DEFAULTS):
        raise ValueError("Unknown model options")
    result["model_config"] = MODEL_DEFAULTS | config.get("model_config", {})
    for name in ("epochs", "batch_size", "patience", "threads", "seed"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    for name in ("learning_rate", "min_delta"):
        value = result[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 or (name == "learning_rate" and value == 0)):
            raise ValueError(f"Invalid {name}")
    if result["label_kind"] != "outcome" or not isinstance(result["identity_disabled"], bool):
        raise ValueError("Use fixed outcome labels and explicit identity control")
    if result["variant"] not in {"mlp", "mlp_context", "context_only", "additive", "additive_context"}:
        raise ValueError("Unknown model variant")
    return result


def load_cache(directory, *, training=True, feature_count=507):
    directory = Path(directory).resolve()
    summary = base.read_json(directory / "summary.json")
    manifest = base.read_json(directory / "feature_manifest.json")
    normalization = base.read_json(directory / "preprocessing.json")
    if (summary.get("stint_policy") != "duration_gte" or summary.get("min_stint_seconds_inclusive") != 60
            or len(manifest["feature_names"]) != feature_count
            or manifest["feature_names"] != normalization["feature_names"]):
        raise ValueError("Require the matched 60-second feature cohort")
    data.check_audit_split_separation(directory)
    vocabulary = data.build_vocabulary(directory)
    names = ("train", "dev") if training else ("test",)
    splits = {name: data.load_split(directory, name, vocabulary, feature_count, use_context=True) for name in names}
    if training:
        data.check_split_separation(splits["train"], splits["dev"])
    hashes = {}
    if training:
        for name in ("summary.json", "feature_manifest.json", "preprocessing.json", "train.npz", "dev.npz",
                     "train_audit.parquet", "dev_audit.parquet"):
            with (directory / name).open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(directory=directory, summary=summary, manifest=manifest, vocabulary=vocabulary,
                splits=splits, hashes=hashes)


def model_split(split, network, identity_disabled=False):
    keys = {tensor.name.split(":")[0] for tensor in network.inputs}
    if not keys <= set(split.features):
        raise ValueError(f"Missing model inputs {keys-set(split.features)}")
    features = {key: split.features[key] for key in keys}
    if identity_disabled:
        for key in ("home_ids", "away_ids"):
            if key in features:
                features[key] = np.zeros_like(features[key])
    return replace(split, features=features)


def identity_diagnostics(network, initial, split, config, original_scores):
    layer_names = {layer.name for layer in network.layers}
    layer_name = "player_embeddings" if "player_embeddings" in layer_names else "player_effects" if "player_effects" in layer_names else None
    if layer_name is None:
        return dict(identity_path=False)
    weights = network.get_layer(layer_name).get_weights()[0]
    norms = np.linalg.norm(weights[1:], axis=1)
    start_norms = np.linalg.norm(initial[1:], axis=1)
    result = dict(identity_path=True, identity_disabled=config["identity_disabled"],
        layer=layer_name, dimensions=weights.shape[1], median_norm=float(np.median(norms)),
        initial_median_norm=float(np.median(start_norms)),
        median_displacement=float(np.median(np.linalg.norm(weights[1:] - initial[1:], axis=1))))
    if config["identity_disabled"]:
        return result
    scores = base.predict(network, split, config["batch_size"], identity_mode="zero")
    original = original_scores.reshape(-1)
    result["original_dev"] = score_metrics(split.target, original)

    def diagnostic(values):
        flat = values.reshape(-1)
        return dict(metrics=score_metrics(split.target, flat),
            mean_absolute_score_change=float(np.mean(np.abs(flat-original))),
            decision_flip_fraction=float(np.mean(np.sign(flat-.5) != np.sign(original-.5))))

    result["masked_dev"] = diagnostic(scores)
    shuffled = []
    for seed in range(123, 128):
        order = np.arange(len(weights))
        order[1:] = np.random.default_rng(seed).permutation(order[1:])
        values = base.predict(network, split, config["batch_size"], identity_mode="shuffle", permutation=order)
        shuffled.append(dict(seed=seed, **diagnostic(values)))
    result["shuffled_dev"] = shuffled
    return result


def run(data_dir, output_dir, config=None, *, cache=None):
    config = validate_config(config)
    output, directory = Path(output_dir).resolve(), Path(data_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep output separate from prepared inputs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    owned = cache is None
    cache = load_cache(directory, feature_count=config["model_config"]["feature_count"]) if owned else cache
    if cache["directory"] != directory:
        raise ValueError("Cache belongs to another dataset")
    network = build_model(len(cache["vocabulary"]) + 1, config["variant"], **config["model_config"])
    initial = network.get_weights()
    initial_hash = hashlib.sha256(b"".join(value.tobytes() for value in initial)).hexdigest()
    names = {layer.name for layer in network.layers}
    identity_layer = "player_embeddings" if "player_embeddings" in names else "player_effects" if "player_effects" in names else None
    initial_identity = network.get_layer(identity_layer).get_weights()[0].copy() if identity_layer else None
    train, dev = [model_split(cache["splits"][name], network, config["identity_disabled"]) for name in ("train", "dev")]
    baseline = float(make_targets(train.target, train.features["minutes"], "outcome").mean(dtype=np.float64))
    trainer = OutcomeTrainer(network, "outcome")
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    output.mkdir(parents=True, exist_ok=True)
    record = config | dict(data_dir=str(directory), baseline_score=baseline,
        initial_weight_sha256=initial_hash, parameter_count=network.count_params(),
        split_policy=cache["summary"].get("split_policy", "chronological"),
        split_manifest_id=cache["summary"].get("split_manifest_id"), input_sha256=cache["hashes"],
        checkpoint_metric="val_outcome_bce", test_used_during_training=False,
        feature_timing=cache["manifest"].get("feature_timing"),
        context_feature_names=list(data.CONTEXT_NAMES) if "context" in train.features else [],
        min_stint_seconds_inclusive=60, training_order="fixed",
        target_interpretation="home win credit: win=1,tie=0.5,loss=0; not outright win probability")
    base.write_json(output / "config.json", record)
    base.write_json(output / "vocabulary.json", cache["vocabulary"])
    if initial_identity is not None:
        np.save(output / "initial_identity.npy", initial_identity, allow_pickle=False)
    shutil.copy2(directory / "preprocessing.json", output / "preprocessing.json")
    checkpoint = base.BestCheckpoint(output)
    started = time.monotonic()
    history = trainer.fit(base.make_dataset(train, "outcome", config["batch_size"]),
        validation_data=base.make_dataset(dev, "outcome", config["batch_size"]),
        epochs=config["epochs"], verbose=2, shuffle=False,
        callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce", mode="min",
            patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output / "history.csv"), keras.callbacks.TerminateOnNaN()])
    if checkpoint.best_epoch is None:
        raise ValueError("Training failed to produce a finite checkpoint")
    network = keras.models.load_model(output / "best.keras")
    metrics = dict(experiment_name=config["experiment_name"], stage=config["stage"], variant=config["variant"],
        best_epoch=checkpoint.best_epoch, epochs_completed=len(history.epoch),
        training_seconds=time.monotonic()-started, test_evaluated=False)
    for name, split in (("train", train), ("dev", dev)):
        result, scores = base.evaluate_split(network, split, config, baseline)
        metrics[name] = result
        base.save_predictions(output, split, scores)
        if name == "dev" and initial_identity is not None:
            diagnostics = identity_diagnostics(network, initial_identity, split, config, scores)
            base.write_json(output / "embedding_diagnostics.json", diagnostics)
    base.write_json(output / "metrics.json", metrics)
    del train, dev, network, trainer, history, initial, initial_identity
    if owned:
        del cache
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, *, cache=None):
    output = Path(output_dir).resolve()
    config = base.read_json(output / "config.json")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    owned = cache is None
    cache = load_cache(config["data_dir"], training=False,
                       feature_count=config["model_config"]["feature_count"]) if owned else cache
    if cache["directory"] != Path(config["data_dir"]).resolve():
        raise ValueError("Evaluation cache belongs to another dataset")
    vocabulary = base.read_json(output / "vocabulary.json")
    if vocabulary != cache["vocabulary"]:
        raise ValueError("Frozen vocabulary and evaluation cache disagree")
    network = keras.models.load_model(output / "best.keras")
    split = model_split(cache["splits"]["test"], network, config["identity_disabled"])
    result, scores = base.evaluate_split(network, split, config, config["baseline_score"])
    base.save_predictions(output, split, scores)
    metrics = base.read_json(output / "metrics.json")
    metrics.update(test=result, test_evaluated=True)
    base.write_json(output / "metrics.json", metrics)
    del split, network
    if owned:
        del cache
    keras.backend.clear_session()
    gc.collect()
    return result
