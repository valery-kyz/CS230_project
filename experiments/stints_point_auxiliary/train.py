"""Fit one shuffled-only point auxiliary, selecting exclusively on outcome BCE."""
import gc
import hashlib
import math
from pathlib import Path
import time

import keras
import numpy as np

from experiments.stints_embedding_only import train as identity
from experiments.stints_model_improvements.train import model_split, identity_diagnostics
from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.targets import make_targets
from .model import build_model, inference_model
from .trainer import PointTrainer, MODES, make_dataset, poisson_nll


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43_min60"


def validate_config(config=None):
    values = dict(config or {})
    mode, alpha = values.pop("auxiliary_target", "baseline"), values.pop("alpha", 0.)
    if (mode not in MODES or isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or alpha < 0 or ((mode == "baseline") != (alpha == 0))):
        raise ValueError("Use a positive weight for home/away/combined, zero for baseline")
    values = identity.validate_config(dict(variant="embedding_context", stage="context",
        experiment_name="baseline", model_config=dict(embedding_l2=0.)) | values)
    if values["variant"] != "embedding_context":
        raise ValueError("Keep the same starting context in every auxiliary comparison")
    return values | dict(auxiliary_target=mode, alpha=float(alpha))


def load_cache(directory, *, training=True):
    summary = base.read_json(Path(directory) / "summary.json")
    if summary.get("split_policy") not in {"random_stint_once", "random_stint_once_subset"}:
        raise ValueError("This experiment uses shuffled data only")
    return identity.load_cache(directory, training=training)


def weight_hash(network):
    return hashlib.sha256(b"".join(value.tobytes() for value in network.get_weights())).hexdigest()


class BestCheckpoint(base.BestCheckpoint):
    def on_epoch_end(self, epoch, logs=None):
        value = float(logs["val_outcome_bce"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite dev outcome BCE")
        if value < self.best:
            self.best, self.best_epoch = value, epoch + 1
            self.model.network.save(self.output / "best_multitask.keras")
            base.write_json(self.output / "best_checkpoint.json", dict(epoch=self.best_epoch, val_outcome_bce=value))


def evaluate_split(network, probability, split, config, baseline, output):
    result, scores = identity.evaluate_split(probability, split, config, baseline)
    base.save_predictions(output, split, scores)
    means = np.concatenate([np.asarray(network(
        {key: value[start:start+config["batch_size"]] for key, value in split.features.items()},
        training=False)["points"]) for start in range(0, len(split), config["batch_size"])])
    if means.shape != split.target.shape or not np.isfinite(means).all() or np.any(means <= 0):
        raise ValueError("Invalid auxiliary point predictions")
    nll = np.asarray(poisson_nll(split.target, means)).mean(axis=0, dtype=np.float64)
    errors = means.astype(np.float64) - split.target
    margin_errors = errors[:, 0] - errors[:, 1]
    active = {"baseline": [], "home": ["home"], "away": ["away"], "combined": ["home", "away"]}
    result["point_metrics"] = dict(active_targets=active[config["auxiliary_target"]],
        home_nll=float(nll[0]), away_nll=float(nll[1]),
        home_rmse=float(np.sqrt(np.mean(errors[:, 0]**2))),
        away_rmse=float(np.sqrt(np.mean(errors[:, 1]**2))),
        diff_rmse=float(np.sqrt(np.mean(margin_errors**2))))
    np.savez_compressed(Path(output) / f"{split.split}_point_predictions.npz", means=means,
        points=split.target, minutes=split.features["minutes"],
        game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str))
    return result, scores


def run(data_dir, output_dir, config=None, *, cache=None):
    config = validate_config(config)
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == directory or output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Keep outputs separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory; preserve partial runs")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = load_cache(directory) if cache is None else cache
    if cache["directory"] != directory or cache["summary"].get("split_policy") not in {
            "random_stint_once", "random_stint_once_subset"}:
        raise ValueError("Cache must belong to the requested shuffled dataset")
    network, probability = build_model(len(cache["vocabulary"])+1, **config["model_config"])
    initial_identity = probability.get_layer("player_embeddings").get_weights()[0].copy()
    train_split, dev = [model_split(cache["splits"][name], probability) for name in ("train", "dev")]
    baseline = float(make_targets(train_split.target, train_split.features["minutes"], "outcome").mean(dtype=np.float64))
    record = config | dict(data_dir=str(directory), baseline_score=baseline,
        initial_weight_sha256=weight_hash(probability), initial_multitask_sha256=weight_hash(network),
        parameter_count=network.count_params(), inference_parameter_count=probability.count_params(),
        split_policy=cache["summary"]["split_policy"], split_manifest_id=cache["summary"].get("split_manifest_id"),
        input_sha256=cache["hashes"], checkpoint_metric="val_outcome_bce", test_used_during_training=False,
        uses_fixed_player_statistics=False, model_input_names=sorted(train_split.features),
        feature_timing="not_applicable_no_player_statistics", min_stint_seconds_inclusive=60,
        auxiliary_family="full_poisson_nll", auxiliary_reduction="mean over active home/away targets",
        target_interpretation="expected home credit: win=1,tie=0.5,loss=0; not outright-win probability",
        training_order="fixed", keras_version=keras.__version__)
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output / "config.json", record)
    base.write_json(output / "vocabulary.json", cache["vocabulary"])
    np.save(output / "initial_identity.npy", initial_identity, allow_pickle=False)
    with (output / "model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line+"\n"), expand_nested=True)
    trainer = PointTrainer(network, config["auxiliary_target"], config["alpha"])
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    checkpoint = BestCheckpoint(output)
    started = time.monotonic()
    history = trainer.fit(make_dataset(train_split, config["batch_size"]),
        validation_data=make_dataset(dev, config["batch_size"]), epochs=config["epochs"], verbose=2,
        shuffle=False, callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce",
            mode="min", patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output / "history.csv"), keras.callbacks.TerminateOnNaN()])
    if checkpoint.best_epoch is None:
        raise ValueError("No finite checkpoint")
    network = keras.models.load_model(output / "best_multitask.keras")
    probability = inference_model(network)
    probability.save(output / "best.keras")
    metrics = dict(experiment_name=config["experiment_name"], stage=config["stage"], variant=config["variant"],
        best_epoch=checkpoint.best_epoch, epochs_completed=len(history.epoch),
        training_seconds=time.monotonic()-started, test_evaluated=False)
    for name, split in (("train", train_split), ("dev", dev)):
        result, scores = evaluate_split(network, probability, split, config, baseline, output)
        metrics[name] = result
        if name == "dev":
            base.write_json(output / "embedding_diagnostics.json",
                identity_diagnostics(probability, initial_identity, split, config, scores))
    base.write_json(output / "metrics.json", metrics)
    del network, probability, trainer, train_split, dev, initial_identity, history
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, *, cache=None):
    output = Path(output_dir).resolve()
    config = base.read_json(output / "config.json")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = load_cache(config["data_dir"], training=False) if cache is None else cache
    if cache["directory"] != Path(config["data_dir"]).resolve():
        raise ValueError("Evaluation cache belongs to another dataset")
    if base.read_json(output / "vocabulary.json") != cache["vocabulary"]:
        raise ValueError("Frozen vocabulary differs")
    network = keras.models.load_model(output / "best_multitask.keras")
    probability = keras.models.load_model(output / "best.keras")
    split = model_split(cache["splits"]["test"], probability)
    result, _ = evaluate_split(network, probability, split, config, config["baseline_score"], output)
    metrics = base.read_json(output / "metrics.json")
    metrics.update(test=result, test_evaluated=True)
    base.write_json(output / "metrics.json", metrics)
    del split, network, probability
    keras.backend.clear_session()
    gc.collect()
    return result
