"""Whole-game MLP training with a fixed split and the selected combined loss."""
from dataclasses import replace
import gc
import math
from pathlib import Path
import shutil
import time

import keras
import numpy as np

from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.metrics import score_metrics, calibration
from experiments.stints_model_improvements.train import identity_diagnostics, model_split
from experiments.stints_point_auxiliary.trainer import PointTrainer, make_dataset, poisson_nll
from experiments.stints_point_auxiliary.train import BestCheckpoint, weight_hash
from . import data
from .model import build_model, inference_model


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
MODEL = dict(feature_count=507, player_embedding_dim=32, encoder_hidden_dim=64,
             pooled_dim=32, scorer_hidden_dim=64, dropout=.25, embedding_l2=0.)
DEFAULTS = dict(seed=42, epochs=150, batch_size=64, learning_rate=.001, patience=20,
    min_delta=.0001, threads=2, experiment_name="combined", alpha=1., identity_disabled=False,
    model_config=MODEL)


def validate_config(config=None):
    values = dict(config or {})
    if set(values)-set(DEFAULTS) or set(values.get("model_config", {}))-set(MODEL):
        raise ValueError("Unknown whole-game experiment option")
    result = DEFAULTS | values
    result["model_config"] = MODEL | values.get("model_config", {})
    for key in ("seed", "epochs", "batch_size", "patience", "threads"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("alpha", "min_delta", "learning_rate"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if result["learning_rate"] == 0 or result["alpha"] not in (0., 1.) or not isinstance(result["identity_disabled"], bool):
        raise ValueError("Use the declared BCE or combined objective")
    return result


def with_identity(split, disabled):
    return replace(split, features={key: np.zeros_like(value) if disabled and key.endswith("_ids") else value
                                    for key, value in split.features.items()})


def evaluate_split(network, split, config, baseline, output):
    predictions = [network({key: value[start:start+config["batch_size"]] for key, value in split.features.items()},
                           training=False) for start in range(0, len(split), config["batch_size"])]
    scores = np.concatenate([np.asarray(row["outcome"]) for row in predictions])
    means = np.concatenate([np.asarray(row["points"]) for row in predictions])
    require = data.require
    require(scores.shape == (len(split), 1) and means.shape == split.target.shape
            and np.isfinite(means).all() and np.all(means > 0), "Invalid whole-game predictions")
    result = dict(metrics=score_metrics(split.target, scores),
        baseline=score_metrics(split.target, np.full((len(split), 1), baseline)),
        calibration=calibration(split.target, scores))
    errors = means.astype(np.float64)-split.target
    nll = np.asarray(poisson_nll(split.target, means)).mean(axis=0, dtype=np.float64)
    result["point_metrics"] = dict(active_targets=["home", "away"] if config["alpha"] else [],
        home_nll=float(nll[0]), away_nll=float(nll[1]),
        home_rmse=float(np.sqrt(np.mean(errors[:, 0]**2))), away_rmse=float(np.sqrt(np.mean(errors[:, 1]**2))),
        diff_rmse=float(np.sqrt(np.mean((errors[:, 0]-errors[:, 1])**2))))
    result["oov_breakdown"] = {name: score_metrics(split.target[mask], scores[mask]) if mask.any() else {"examples": 0}
        for name, mask in (("all_players_seen", ~split.unseen), ("contains_unseen_player", split.unseen))}
    base.save_predictions(output, split, scores)
    np.savez_compressed(Path(output)/f"{split.split}_point_predictions.npz", means=means, points=split.target,
                        game_ids=split.game_ids, minutes=split.features["minutes"])
    return result, scores


def run(data_dir, output_dir, config=None, *, cache=None):
    config = validate_config(config)
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep output artifacts separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory; preserve partial fits")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = data.load_cache(directory) if cache is None else cache
    if cache["directory"] != directory:
        raise ValueError("Cache belongs to another dataset")
    network, probability = build_model(len(cache["vocabulary"])+1, cache["max_players"], **config["model_config"])
    initial_identity = probability.get_layer("player_embeddings").get_weights()[0].copy()
    baseline = float(np.mean(cache["splits"]["train"].target[:, 0] > cache["splits"]["train"].target[:, 1]))
    record = config | dict(data_dir=str(directory), baseline_score=baseline, sample_unit="game",
        split_policy="random_game_permutation", split_seed=cache["split_manifest"]["seed"],
        input_sha256=cache["hashes"], initial_weight_sha256=weight_hash(probability),
        initial_multitask_sha256=weight_hash(network), model_input_names=sorted(cache["splits"]["train"].features),
        parameter_count=network.count_params(), inference_parameter_count=probability.count_params(),
        uses_fixed_player_statistics=True, feature_timing=cache["manifest"].get("feature_timing"),
        minute_weights="individual observed minutes / sum of team player minutes",
        auxiliary_target="combined" if config["alpha"] else "baseline",
        auxiliary_family="full_poisson_nll", auxiliary_reduction="mean over home/away targets",
        target_interpretation="literal final home-win probability, including overtime; no tied games",
        checkpoint_metric="val_outcome_bce", test_used_during_training=False,
        training_order="fixed", keras_version=keras.__version__, max_players=cache["max_players"])
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output/"config.json", record)
    base.write_json(output/"vocabulary.json", cache["vocabulary"])
    np.save(output/"initial_identity.npy", initial_identity, allow_pickle=False)
    for filename in ("preprocessing.json", "feature_manifest.json", "split_manifest.json"):
        shutil.copy2(directory/filename, output/filename)
    with (output/"model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line+"\n"), expand_nested=True)
    splits = {name: with_identity(split, config["identity_disabled"]) for name, split in cache["splits"].items()}
    trainer = PointTrainer(network, "combined" if config["alpha"] else "baseline", config["alpha"])
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    checkpoint, started = BestCheckpoint(output), time.monotonic()
    history = trainer.fit(make_dataset(splits["train"], config["batch_size"]),
        validation_data=make_dataset(splits["dev"], config["batch_size"]), epochs=config["epochs"], verbose=2,
        shuffle=False, callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce", mode="min",
            patience=config["patience"], min_delta=config["min_delta"]), keras.callbacks.CSVLogger(output/"history.csv"),
            keras.callbacks.TerminateOnNaN()])
    if checkpoint.best_epoch is None:
        raise ValueError("No finite whole-game checkpoint")
    network = keras.models.load_model(output/"best_multitask.keras")
    probability = inference_model(network)
    probability.save(output/"best.keras")
    metrics = dict(experiment_name=config["experiment_name"], best_epoch=checkpoint.best_epoch,
        epochs_completed=len(history.epoch), training_seconds=time.monotonic()-started, test_evaluated=False)
    for name, split in splits.items():
        result, scores = evaluate_split(network, split, config, baseline, output)
        metrics[name] = result
        if name == "dev":
            base.write_json(output/"embedding_diagnostics.json", identity_diagnostics(probability,
                initial_identity, model_split(split, probability), config, scores))
    base.write_json(output/"metrics.json", metrics)
    del network, probability, trainer, splits, initial_identity, history
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, *, cache=None):
    output = Path(output_dir).resolve()
    config = base.read_json(output/"config.json")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = data.load_cache(config["data_dir"], training=False) if cache is None else cache
    if cache["directory"] != Path(config["data_dir"]).resolve() or cache["vocabulary"] != base.read_json(output/"vocabulary.json"):
        raise ValueError("Evaluation data or vocabulary differs")
    network = keras.models.load_model(output/"best_multitask.keras")
    split = with_identity(cache["splits"]["test"], config["identity_disabled"])
    result, _ = evaluate_split(network, split, config, config["baseline_score"], output)
    metrics = base.read_json(output/"metrics.json")
    metrics.update(test=result, test_evaluated=True)
    base.write_json(output/"metrics.json", metrics)
    del network, split
    keras.backend.clear_session()
    gc.collect()
    return result
