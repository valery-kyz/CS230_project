"""Fit matched unblended standalone and ridge-correction models on the midseason split."""

import argparse
from fcntl import LOCK_EX, flock
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models import coplay, ridge
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE, _fit_attention, _write_json
from ..whole_game_attention_comparison import evaluate, read_partition, score
from .fit_demo_splits import fresh_ridge
from .midseason_data import DATA
from .model import build_hybrid
from .standalone_fit import fit_checkpoint


HYBRID_VARIANTS = {"hybrid_42": "0", "hybrid_4x32_42": "4x32"}
MODEL_SEEDS = {"standalone_42": 42, "standalone_142": 142, **dict.fromkeys(HYBRID_VARIANTS, 42)}


def fit_hybrid(training, validation, work, config, *, build_model=None, prepared_ridge=None):
    seed = config["training_seed"]
    inputs = coplay.ATTENTION_INPUTS
    width = training["home"].shape[1]
    frozen, oof_logits = fresh_ridge(training, seed, width) if prepared_ridge is None else prepared_ridge
    if oof_logits.shape != (len(training["game_id"]), 1) or not np.isfinite(oof_logits).all():
        raise ValueError("Expected one finite ridge offset for every attention training game")
    ridge_val = score(frozen, validation, ridge.CORE_INPUTS)["logit"]
    train_inputs = {key: training[key] for key in inputs}
    val_inputs = {key: validation[key] for key in inputs}
    train_inputs["ridge_offset"] = oof_logits
    val_inputs["ridge_offset"] = ridge_val[:, None]
    keras.utils.set_random_seed(seed)
    if build_model is None:
        build_model = partial(build_hybrid, HYBRID_VARIANTS[config["model"]])
    fit, export = build_model(width, frozen)
    protocol = config.get("protocol", {})
    epoch = _fit_attention(
        fit, train_inputs, val_inputs, training["home_win"].astype("float32")[:, None],
        validation["home_win"].astype("float32")[:, None], work, config["epochs"],
        debug=False, profile_batch=None, include_initial=True,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"],
        monitor_prediction_loss=bool(protocol.get("teammate_qk_l2") or protocol.get("teammate_row_l2")),
    )
    export.save(work / "model.keras")
    saved = keras.saving.load_model(work / "model.keras", compile=False)
    prediction_file = work / "predictions-validation.parquet"
    metrics = evaluate(saved, validation, prediction_file, inputs)
    predictions = pd.read_parquet(prediction_file, columns=["base_logit", "total_logit", "correction_logit"])
    np.testing.assert_allclose(predictions.base_logit, ridge_val, rtol=0, atol=1e-9)
    np.testing.assert_allclose(predictions.total_logit, ridge_val + predictions.correction_logit, rtol=0, atol=1e-9)
    history = json.loads((work / "history.json").read_text())
    losses = [history["initial_validation_loss"], *history["val_loss"]]
    np.testing.assert_allclose(metrics["win_log_loss"], losses[epoch], rtol=0, atol=2e-6)
    _write_json(work / "result.json", {**config, "selected_epoch": epoch, "validation": metrics,
                                       "trainable_parameters": fit.count_params()})


def fit_prepared(data, target, seed, fit_checkpoint_fn, *, protocol=None, learning_rate=LEARNING_RATE,
                 batch_size=BATCH_SIZE):
    name = target.name
    settings = {"model": name, "training_seed": seed, "epochs": 150, "batch_size": batch_size,
                "learning_rate": learning_rate,
                "data_manifest_sha256": sha256((data / "manifest.json").read_bytes()).hexdigest()}
    if protocol is not None:
        settings["protocol"] = protocol
    with (target.parent / f".{name}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            result = json.loads((target / "result.json").read_text())
            if any(result.get(k) != v for k, v in settings.items()):
                raise ValueError(f"Existing checkpoint uses different data or fit settings at {target}")
            if not (target / "model.keras").is_file():
                raise ValueError(f"Missing exported checkpoint at {target}")
            return
        training = read_partition(data, "train", coplay.ATTENTION_INPUTS)
        validation = read_partition(data, "validation", coplay.ATTENTION_INPUTS)
        with TemporaryDirectory(dir=target.parent, prefix=f".fit-{name}-") as temporary:
            work = Path(temporary) / "checkpoint"
            work.mkdir()
            fit_checkpoint_fn(training, validation, work, settings)
            work.rename(target)


def fit_model(name):
    seed = MODEL_SEEDS[name]
    fit = fit_hybrid if name in HYBRID_VARIANTS else partial(fit_checkpoint, "0", seed)
    fit_prepared(DATA, DATA.parent / name, seed, fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_SEEDS, required=True)
    fit_model(parser.parse_args().model)
