"""BCE-only training on the frozen six-season shuffled whole-game partition."""
import gc
import math
from pathlib import Path
import shutil
import time

import keras
import numpy as np
import tensorflow as tf

from experiments.whole_game_player_vectors import data
from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.trainer import OutcomeTrainer
from experiments.stints_outcome_labels.metrics import score_metrics, calibration
from experiments.stints_model_improvements.train import identity_diagnostics, model_split
from experiments.stints_point_auxiliary.train import weight_hash
from .model import build_model


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
MODEL = dict(feature_count=507, player_embedding_dim=128, state_dim=128, encoder_hidden_dim=128,
    head_hidden_dim=128, head_second_dim=64, attention_heads=4, ffn_dim=256,
    dropout=.25, attention_dropout=.1, architecture="mlp", embedding_l2=0.)
DEFAULTS = dict(seed=42, epochs=150, batch_size=64, learning_rate=.001, patience=20, min_delta=.0001,
    threads=2, experiment_name="mlp_128", identity_disabled=False, model_config=MODEL)
INPUT_NAMES = {f"{side}_{kind}" for side in ("home", "away") for kind in ("stats", "ids", "weights")}


def validate_config(config=None):
    config = dict(config or {})
    if set(config)-set(DEFAULTS) or set(config.get("model_config", {}))-set(MODEL):
        raise ValueError("Unknown BCE attention experiment option")
    result = DEFAULTS | config
    result["model_config"] = MODEL | config.get("model_config", {})
    for key in ("seed", "epochs", "batch_size", "threads", "patience"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate", "min_delta"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if result["learning_rate"] == 0 or result["identity_disabled"] is not False:
        raise ValueError("Use enabled learned IDs and a positive learning rate")
    return result


def make_dataset(split, batch_size):
    names = INPUT_NAMES
    outcome = (split.target[:, 0] > split.target[:, 1]).astype(np.float32)[:, None]
    def batches():
        for start in range(0, len(split), batch_size):
            features = {key:split.features[key][start:start+batch_size] for key in names}
            labels = outcome[start:start+batch_size]
            yield features, dict(training=labels, outcome=labels)
    signature = ({key:tf.TensorSpec((None, *split.features[key].shape[1:]), tf.as_dtype(split.features[key].dtype))
                  for key in names}, {key:tf.TensorSpec((None, 1), tf.float32) for key in ("training", "outcome")})
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split)/batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def component_hashes(network):
    return {name:weight_hash(network.get_layer(name)) for name in (
        "player_embeddings", "player_encoder", "outcome_head", "home_logit")}


def evaluate_split(network, split, config, baseline, output):
    scores = np.concatenate([np.asarray(network(
        {key:split.features[key][start:start+config["batch_size"]] for key in INPUT_NAMES}, training=False))
        for start in range(0, len(split), config["batch_size"])])
    result = dict(metrics=score_metrics(split.target, scores),
        baseline=score_metrics(split.target, np.full((len(split), 1), baseline)),
        calibration=calibration(split.target, scores))
    result["oov_breakdown"] = {name:score_metrics(split.target[mask], scores[mask]) if mask.any() else {"examples":0}
        for name,mask in (("all_players_seen", ~split.unseen), ("contains_unseen_player", split.unseen))}
    base.save_predictions(output, split, scores)
    return result, scores


def run(data_dir, output_dir, config=None, *, cache=None):
    config = validate_config(config)
    directory, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    data.require(not (output == directory or output.is_relative_to(directory) or directory.is_relative_to(output)),
                 "Keep outputs separate from prepared data")
    data.require(not output.exists() or not any(output.iterdir()), "Use a fresh directory; preserve partial runs")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = data.load_cache(directory) if cache is None else cache
    data.require(cache["directory"] == directory, "Cache belongs to another dataset")
    network = build_model(len(cache["vocabulary"])+1, cache["max_players"], **config["model_config"])
    initial = network.get_layer("player_embeddings").get_weights()[0].copy()
    training = cache["splits"]["train"]
    baseline = float(np.mean(training.target[:, 0] > training.target[:, 1]))
    record = config | dict(data_dir=str(directory), sample_unit="game", split_policy="random_game_permutation",
        split_seed=cache["split_manifest"]["seed"], baseline_score=baseline, input_sha256=cache["hashes"],
        initial_weight_sha256=weight_hash(network), initial_components=component_hashes(network),
        model_input_names=sorted(INPUT_NAMES), parameter_count=network.count_params(),
        uses_fixed_player_statistics=True, feature_timing=cache["manifest"].get("feature_timing"),
        loss="binary_crossentropy", auxiliary_losses=[], embedding_l2=config["model_config"]["embedding_l2"],
        minute_weights="normalized individual observed minutes", minute_share_input=True,
        attention_prior="log key minute share; padded keys/queries excluded", pooling="exact minute-weighted mean",
        actual_coplay_used=False, checkpoint_metric="val_outcome_bce", test_used_during_training=False,
        target_interpretation="final home-win probability, including overtime", training_order="fixed",
        keras_version=keras.__version__, max_players=cache["max_players"])
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output/"config.json", record)
    base.write_json(output/"vocabulary.json", cache["vocabulary"])
    np.save(output/"initial_identity.npy", initial, allow_pickle=False)
    for filename in ("preprocessing.json", "feature_manifest.json", "split_manifest.json"):
        shutil.copy2(directory/filename, output/filename)
    with (output/"model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line: stream.write(line+"\n"), expand_nested=True)
    trainer = OutcomeTrainer(network, "outcome")
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), jit_compile=False)
    checkpoint, started = base.BestCheckpoint(output), time.monotonic()
    history = trainer.fit(make_dataset(training, config["batch_size"]),
        validation_data=make_dataset(cache["splits"]["dev"], config["batch_size"]), epochs=config["epochs"],
        verbose=2, shuffle=False, callbacks=[checkpoint, keras.callbacks.EarlyStopping(monitor="val_outcome_bce",
            mode="min", patience=config["patience"], min_delta=config["min_delta"]),
            keras.callbacks.CSVLogger(output/"history.csv"), keras.callbacks.TerminateOnNaN()])
    data.require(checkpoint.best_epoch is not None, "No finite BCE checkpoint")
    network = keras.models.load_model(output/"best.keras")
    metrics = dict(experiment_name=config["experiment_name"], best_epoch=checkpoint.best_epoch,
        epochs_completed=len(history.epoch), training_seconds=time.monotonic()-started, test_evaluated=False)
    for name,split in cache["splits"].items():
        result, scores = evaluate_split(network, split, config, baseline, output)
        metrics[name] = result
        if name == "dev":
            base.write_json(output/"embedding_diagnostics.json",
                identity_diagnostics(network, initial, model_split(split, network), config, scores))
    base.write_json(output/"metrics.json", metrics)
    del network, trainer, initial, history, training
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir, *, cache=None):
    output = Path(output_dir).resolve()
    config = data.read(output/"config.json")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"], config["threads"])
    cache = data.load_cache(config["data_dir"], training=False) if cache is None else cache
    data.require(cache["directory"] == Path(config["data_dir"]).resolve()
        and cache["vocabulary"] == data.read(output/"vocabulary.json"), "Frozen vocabulary or test data differs")
    network = keras.models.load_model(output/"best.keras")
    result, _ = evaluate_split(network, cache["splits"]["test"], config, config["baseline_score"], output)
    metrics = data.read(output/"metrics.json")
    metrics.update(test=result, test_evaluated=True)
    base.write_json(output/"metrics.json", metrics)
    del network
    keras.backend.clear_session()
    gc.collect()
    return result
