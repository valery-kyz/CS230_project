"""Compact player/team BCE models, with matched team-ID ablation and L2."""
from dataclasses import replace
import gc
import math
from pathlib import Path
import shutil
import time

import keras
import numpy as np
import tensorflow as tf

from experiments.whole_game_player_vectors import data as source
from experiments.stints_outcome_labels import train as base
from experiments.stints_outcome_labels.trainer import OutcomeTrainer
from experiments.stints_outcome_labels.metrics import score_metrics, calibration
from experiments.stints_model_improvements.train import identity_diagnostics, model_split
from experiments.stints_point_auxiliary.train import weight_hash
from . import data
from .model import build_model


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
MODEL = dict(feature_count=507,player_embedding_dim=8,team_embedding_dim=4,encoder_hidden_dim=16,
    state_dim=8,head_hidden_dim=16,head_second_dim=8,dropout=.3,kernel_l2=1e-4,embedding_l2=1e-6)
DEFAULTS = dict(seed=42,epochs=150,batch_size=64,learning_rate=.001,patience=20,min_delta=.0001,
    threads=2,experiment_name="player_team",identity_disabled=False,team_disabled=False,model_config=MODEL)
INPUT_NAMES = {f"{side}_{kind}" for side in ("home","away") for kind in ("stats","ids","weights","team_id")}


def validate_config(config=None):
    values = dict(config or {})
    source.require(not(set(values)-set(DEFAULTS)) and not(set(values.get("model_config",{}))-set(MODEL)),
                   "Unknown small-model option")
    result = DEFAULTS | values
    result["model_config"] = MODEL | values.get("model_config",{})
    for key in ("seed","epochs","batch_size","patience","threads"):
        value = result[key]
        source.require(isinstance(value,int) and not isinstance(value,bool) and value >= (0 if key == "seed" else 1),
                       f"Invalid {key}")
    for key in ("learning_rate","min_delta"):
        value = result[key]
        source.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
                       and value >= 0, f"Invalid {key}")
    source.require(result["learning_rate"] > 0 and result["identity_disabled"] is False
        and isinstance(result["team_disabled"],bool), "Keep learned player IDs and a valid team ablation")
    return result


def with_teams(split, disabled):
    return replace(split,features={key:np.zeros_like(value) if disabled and key.endswith("_team_id") else value
                                  for key,value in split.features.items()})


def make_dataset(split,batch_size):
    labels = (split.target[:,0] > split.target[:,1]).astype(np.float32)[:,None]
    def batches():
        for start in range(0,len(split),batch_size):
            yield ({key:split.features[key][start:start+batch_size] for key in INPUT_NAMES},
                   {key:labels[start:start+batch_size] for key in ("training","outcome")})
    signature = ({key:tf.TensorSpec((None,*split.features[key].shape[1:]),tf.as_dtype(split.features[key].dtype))
                  for key in INPUT_NAMES}, {key:tf.TensorSpec((None,1),tf.float32) for key in ("training","outcome")})
    dataset = tf.data.Dataset.from_generator(batches,output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split)/batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def predict(network,split,batch_size,*,team_mode="normal",permutation=None):
    result = []
    for start in range(0,len(split),batch_size):
        features = {key:split.features[key][start:start+batch_size] for key in INPUT_NAMES}
        if team_mode == "zero":
            features.update({f"{side}_team_id":np.zeros_like(features[f"{side}_team_id"]) for side in ("home","away")})
        elif team_mode == "shuffle":
            source.require(permutation is not None, "Team permutation is required")
            features.update({f"{side}_team_id":permutation[features[f"{side}_team_id"]] for side in ("home","away")})
        elif team_mode != "normal":
            raise ValueError("Unknown team perturbation")
        result.append(np.asarray(network(features,training=False)))
    scores = np.concatenate(result)
    source.require(scores.shape == (len(split),1) and np.isfinite(scores).all() and np.all((scores >= 0)&(scores <= 1)),
                   "Invalid small-model probabilities")
    return scores


def team_diagnostics(network,initial,split,config,scores):
    weights = network.get_layer("team_embeddings").get_weights()[0]
    record = dict(team_disabled=config["team_disabled"],dimensions=weights.shape[1],
        median_norm=float(np.median(np.linalg.norm(weights[1:],axis=1))),
        initial_median_norm=float(np.median(np.linalg.norm(initial[1:],axis=1))),
        median_displacement=float(np.median(np.linalg.norm(weights[1:]-initial[1:],axis=1))),
        original_dev=score_metrics(split.target,scores))
    def measure(values):
        return dict(metrics=score_metrics(split.target,values),
            mean_absolute_score_change=float(np.mean(np.abs(values-scores))),
            decision_flip_fraction=float(np.mean(np.sign(values-.5) != np.sign(scores-.5))))
    record["masked_dev"] = measure(predict(network,split,config["batch_size"],team_mode="zero"))
    record["shuffled_dev"] = []
    for seed in range(123,128):
        order = np.arange(len(weights))
        order[1:] = np.random.default_rng(seed).permutation(order[1:])
        record["shuffled_dev"].append(dict(seed=seed,**measure(predict(network,split,config["batch_size"],
                                                                    team_mode="shuffle",permutation=order))))
    return record


def evaluate_split(network,split,config,baseline,output):
    scores = predict(network,split,config["batch_size"])
    result = dict(metrics=score_metrics(split.target,scores),
        baseline=score_metrics(split.target,np.full((len(split),1),baseline)),
        calibration=calibration(split.target,scores))
    result["oov_breakdown"] = {name:score_metrics(split.target[mask],scores[mask]) if mask.any() else {"examples":0}
        for name,mask in (("all_players_seen",~split.unseen),("contains_unseen_player",split.unseen))}
    base.save_predictions(output,split,scores)
    return result,scores


def run(data_dir,output_dir,config=None,*,cache=None,team_scope="global"):
    config = validate_config(config)
    directory,output = Path(data_dir).resolve(),Path(output_dir).resolve()
    source.require(not(output == directory or output.is_relative_to(directory) or directory.is_relative_to(output)),
                   "Keep outputs separate from prepared data")
    source.require(not output.exists() or not any(output.iterdir()), "Use a fresh directory; preserve partial runs")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"],config["threads"])
    cache = data.load_cache(directory,team_scope=team_scope) if cache is None else cache
    source.require(cache["directory"] == directory and cache.get("team_scope","global") == team_scope,
                   "Cache belongs to another dataset or team scope")
    network = build_model(len(cache["vocabulary"])+1,len(cache["team_vocabulary"])+1,cache["max_players"],**config["model_config"])
    initial = network.get_layer("player_embeddings").get_weights()[0].copy()
    initial_team = network.get_layer("team_embeddings").get_weights()[0].copy()
    splits = {name:with_teams(split,config["team_disabled"]) for name,split in cache["splits"].items()}
    training = splits["train"]
    baseline = float(np.mean(training.target[:,0] > training.target[:,1]))
    record = config | dict(data_dir=str(directory),sample_unit="game",split_policy="random_game_permutation",
        split_seed=cache["split_manifest"]["seed"],baseline_score=baseline,input_sha256=cache["hashes"],
        initial_weight_sha256=weight_hash(network),parameter_count=network.count_params(),model_input_names=sorted(INPUT_NAMES),
        initial_components={name:weight_hash(network.get_layer(name)) for name in (
            "player_embeddings","player_encoder","outcome_head","home_logit")},
        team_scope=team_scope,team_vocabulary_size=len(cache["team_vocabulary"]),
        team_training_audit_sha256=cache.get("team_training_audit_sha256"),
        uses_fixed_player_statistics=True,feature_timing=cache["manifest"].get("feature_timing"),
        loss="binary_crossentropy",regularization="L2 kernels and identity tables",auxiliary_losses=[],
        minute_share_input=True,pooling="exact individual-minute-weighted mean",attention=False,
        identity_scope=("global NBA player vectors; independent (NBA team ID, season) vectors; shared home/away"
            if team_scope == "season" else "one global NBA player/team vector, reused across seasons and home/away"),
        checkpoint_metric="val_outcome_bce",test_used_during_training=False,training_order="fixed",
        target_interpretation="final home-win probability, including overtime",max_players=cache["max_players"],keras_version=keras.__version__)
    output.mkdir(parents=True,exist_ok=True)
    base.write_json(output/"config.json",record)
    base.write_json(output/"vocabulary.json",cache["vocabulary"])
    base.write_json(output/"team_vocabulary.json",cache["team_vocabulary"])
    np.save(output/"initial_identity.npy",initial,allow_pickle=False)
    np.save(output/"initial_team.npy",initial_team,allow_pickle=False)
    for name in ("preprocessing.json","feature_manifest.json","split_manifest.json"):
        shutil.copy2(directory/name,output/name)
    with (output/"model_summary.txt").open("w") as stream:
        network.summary(print_fn=lambda line:stream.write(line+"\n"),expand_nested=True)
    trainer = OutcomeTrainer(network,"outcome")
    trainer.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]),jit_compile=False)
    checkpoint,started = base.BestCheckpoint(output),time.monotonic()
    history = trainer.fit(make_dataset(training,config["batch_size"]),
        validation_data=make_dataset(splits["dev"],config["batch_size"]),epochs=config["epochs"],verbose=2,shuffle=False,
        callbacks=[checkpoint,keras.callbacks.EarlyStopping(monitor="val_outcome_bce",mode="min",patience=config["patience"],
            min_delta=config["min_delta"]),keras.callbacks.CSVLogger(output/"history.csv"),keras.callbacks.TerminateOnNaN()])
    source.require(checkpoint.best_epoch is not None,"No finite compact-model checkpoint")
    network = keras.models.load_model(output/"best.keras")
    metrics = dict(experiment_name=config["experiment_name"],best_epoch=checkpoint.best_epoch,
        epochs_completed=len(history.epoch),training_seconds=time.monotonic()-started,test_evaluated=False)
    for name,split in splits.items():
        result,scores = evaluate_split(network,split,config,baseline,output)
        metrics[name] = result
        if name == "dev":
            base.write_json(output/"embedding_diagnostics.json",identity_diagnostics(network,initial,
                model_split(split,network),config,scores))
            base.write_json(output/"team_diagnostics.json",team_diagnostics(network,initial_team,split,config,scores))
    base.write_json(output/"metrics.json",metrics)
    del network,trainer,initial,initial_team,splits,training,history
    keras.backend.clear_session()
    gc.collect()
    return metrics


def evaluate(output_dir,*,cache=None):
    output = Path(output_dir).resolve()
    config = source.read(output/"config.json")
    keras.backend.clear_session()
    base.configure_runtime(config["seed"],config["threads"])
    scope = config.get("team_scope","global")
    cache = data.load_cache(config["data_dir"],training=False,team_scope=scope) if cache is None else cache
    source.require(cache["directory"] == Path(config["data_dir"]).resolve()
        and cache.get("team_scope","global") == scope
        and cache["vocabulary"] == source.read(output/"vocabulary.json")
        and cache["team_vocabulary"] == source.read(output/"team_vocabulary.json"),"Frozen data or identity mapping differs")
    if config.get("team_training_audit_sha256") is not None:
        source.require(config["team_training_audit_sha256"] == cache.get("team_training_audit_sha256"),
                       "Training team identity source changed")
    network = keras.models.load_model(output/"best.keras")
    split = with_teams(cache["splits"]["test"],config["team_disabled"])
    result,_ = evaluate_split(network,split,config,config["baseline_score"],output)
    metrics = source.read(output/"metrics.json")
    metrics.update(test=result,test_evaluated=True)
    base.write_json(output/"metrics.json",metrics)
    del network,split
    keras.backend.clear_session()
    gc.collect()
    return result
