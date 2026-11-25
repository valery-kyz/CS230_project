"""Metadata-only fitting and frozen evaluation of embedding-only stint models."""
from __future__ import annotations

import gc
import hashlib
import math
from pathlib import Path
import time

import keras
import numpy as np

from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.metrics import score_metrics
from experiments.stints_outcome_labels.targets import make_targets
from experiments.stints_outcome_labels.trainer import OutcomeTrainer
from experiments.stints_model_improvements.train import model_split, identity_diagnostics
from . import data
from .model import build_model


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2_min60"
MODEL_DEFAULTS = dict(player_embedding_dim=8, encoder_hidden_dim=64, pooled_dim=32,
    scorer_hidden_dim=32, embedding_l2=1e-6, context_dim=6)
DEFAULTS = dict(epochs=100, batch_size=2024, learning_rate=.001, patience=12,
    min_delta=.0001, seed=42, threads=4, label_kind="outcome", experiment_name="embeddings",
    stage="regularization", variant="embedding_only", identity_disabled=False,
    parent_experiment=None, model_config=MODEL_DEFAULTS)


def validate_config(config=None):
    config = dict(config or {})
    if set(config) - set(DEFAULTS) or set(config.get("model_config", {})) - set(MODEL_DEFAULTS):
        raise ValueError("Unknown config option; fixed player-statistics inputs are unsupported")
    values = DEFAULTS | config
    values["model_config"] = MODEL_DEFAULTS | config.get("model_config", {})
    for name in ("epochs", "batch_size", "patience", "threads", "seed"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    for name in ("learning_rate", "min_delta"):
        value = values[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 or (name == "learning_rate" and value == 0)):
            raise ValueError(f"Invalid {name}")
    if (values["variant"] not in {"embedding_only", "embedding_context"}
            or values["label_kind"] != "outcome" or values["identity_disabled"] is not False):
        raise ValueError("Require enabled, learned player identities and outcome credit labels")
    return values


def load_cache(directory, *, training=True):
    directory = Path(directory).resolve()
    summary = base.read_json(directory / "summary.json")
    if summary.get("min_stint_seconds_inclusive") != 60 or summary.get("stint_policy") != "duration_gte":
        raise ValueError("Use the inclusive 60-second cohort")
    data.check_audit_split_separation(directory)
    vocabulary = data.build_vocabulary(directory)
    names = ("train", "dev") if training else ("test",)
    splits = {name: data.load_split(directory, name, vocabulary, use_context=True) for name in names}
    if training:
        data.check_split_separation(splits["train"], splits["dev"])
    hashes = {}
    for name in ["summary.json", *[f"{split}_audit.parquet" for split in names]]:
        with (directory / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(directory=directory, summary=summary, vocabulary=vocabulary, splits=splits, hashes=hashes)


def evaluate_split(network, split, config, baseline):
    result, scores = base.evaluate_split(network, split, config, baseline)
    unseen = np.any(split.features["home_ids"] == 0, axis=1) | np.any(split.features["away_ids"] == 0, axis=1)
    result["oov_breakdown"] = {}
    for name, mask in (("all_players_seen", ~unseen), ("contains_unseen_player", unseen)):
        result["oov_breakdown"][name] = (score_metrics(split.target[mask], scores[mask]) if mask.any()
                                          else {"examples": 0})
    return result, scores


def run(data_dir, output_dir, config=None, *, cache=None):
    config = validate_config(config)
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep outputs separate from prepared inputs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    owned = cache is None
    cache = load_cache(directory) if owned else cache
    if cache["directory"] != directory:
        raise ValueError("Cache belongs to another dataset")
    network = build_model(len(cache["vocabulary"]) + 1,
        use_context=config["variant"] == "embedding_context", **config["model_config"])
    initial = network.get_weights()
    initial_hash = hashlib.sha256(b"".join(value.tobytes() for value in initial)).hexdigest()
    initial_identity = network.get_layer("player_embeddings").get_weights()[0].copy()
    train, dev = [model_split(cache["splits"][name], network) for name in ("train", "dev")]
    required = {tensor.name.split(":")[0] for tensor in network.inputs}
    if required - {"home_ids", "away_ids", "minutes", "context"}:
        raise ValueError("Embedding-only model has an unexpected fixed-statistics input")
    baseline = float(make_targets(train.target, train.features["minutes"], "outcome").mean(dtype=np.float64))
    trainer = OutcomeTrainer(network, "outcome")
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    output.mkdir(parents=True, exist_ok=True)
    record = config | dict(data_dir=str(directory), baseline_score=baseline,
        initial_weight_sha256=initial_hash, parameter_count=network.count_params(),
        split_policy=cache["summary"].get("split_policy", "chronological"),
        split_manifest_id=cache["summary"].get("split_manifest_id"), input_sha256=cache["hashes"],
        checkpoint_metric="val_outcome_bce", test_used_during_training=False,
        uses_fixed_player_statistics=False, model_input_names=sorted(required),
        feature_timing="not_applicable_no_player_statistics", min_stint_seconds_inclusive=60,
        target_interpretation="expected home credit: win=1,tie=0.5,loss=0; not outright-win probability",
        training_order="fixed", keras_version=keras.__version__, tensorflow_version=__import__("tensorflow").__version__)
    base.write_json(output / "config.json", record)
    base.write_json(output / "vocabulary.json", cache["vocabulary"])
    np.save(output / "initial_identity.npy", initial_identity, allow_pickle=False)
    with (output / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line + "\n"), expand_nested=True)
    checkpoint = base.BestCheckpoint(output)
    started = time.monotonic()
    history = trainer.fit(base.make_dataset(train, "outcome", config["batch_size"]),
        validation_data=base.make_dataset(dev, "outcome", config["batch_size"]),
        epochs=config["epochs"], verbose=2, shuffle=False,
        callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce", mode="min",
            patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output / "history.csv"), keras.callbacks.TerminateOnNaN()])
    if checkpoint.best_epoch is None:
        raise ValueError("No finite checkpoint")
    network = keras.models.load_model(output / "best.keras")
    metrics = dict(experiment_name=config["experiment_name"], stage=config["stage"], variant=config["variant"],
        best_epoch=checkpoint.best_epoch, epochs_completed=len(history.epoch),
        training_seconds=time.monotonic()-started, test_evaluated=False)
    for name, split in (("train", train), ("dev", dev)):
        result, scores = evaluate_split(network, split, config, baseline)
        metrics[name] = result
        base.save_predictions(output, split, scores)
        if name == "dev":
            base.write_json(output / "embedding_diagnostics.json",
                identity_diagnostics(network, initial_identity, split, config, scores))
    base.write_json(output / "metrics.json", metrics)
    del train, dev, network, trainer, initial, initial_identity, history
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
    cache = load_cache(config["data_dir"], training=False) if owned else cache
    if cache["directory"] != Path(config["data_dir"]).resolve():
        raise ValueError("Evaluation cache belongs to another dataset")
    if base.read_json(output / "vocabulary.json") != cache["vocabulary"]:
        raise ValueError("Frozen vocabulary differs")
    network = keras.models.load_model(output / "best.keras")
    split = model_split(cache["splits"]["test"], network)
    result, scores = evaluate_split(network, split, config, config["baseline_score"])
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
