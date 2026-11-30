"""Fit the wider heads, LeakyReLU scorer, and a second ordinary standalone model."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, _model_inputs, build_coplay_attention
from nba_lineup_demo.train import _fit_attention, _write_json
from ..whole_game_attention_comparison import REFERENCE, evaluate, read_partition
from .model import CapacityBackbone
from .run import ARTIFACTS


def build_standalone(variant, width, home_bias):
    if variant == "0":
        return build_coplay_attention(width, home_bias)
    inputs = _model_inputs(width)
    backbone = CapacityBackbone(variant, home_bias=home_bias, zero_output=False, name="coplay_backbone")
    logit = backbone(inputs)
    return keras.Model(inputs, logit), keras.Model(inputs, {"logit": logit}, name="coplay_attention")


def fit_checkpoint(variant, seed, training, validation, work, config):
    train_inputs, val_inputs = [{k: d[k] for k in ATTENTION_INPUTS} for d in (training, validation)]
    train_wins, val_wins = [d["home_win"].astype("float32")[:, None] for d in (training, validation)]
    frequency = float(train_wins.mean())
    keras.utils.set_random_seed(seed)
    fit, export = build_standalone(variant, training["home"].shape[1], np.log(frequency / (1 - frequency)))
    epoch = _fit_attention(fit, train_inputs, val_inputs, train_wins, val_wins, work, config["epochs"],
                           debug=False, profile_batch=None, include_initial=False,
                           learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    export.save(work / "model.keras")
    saved = keras.saving.load_model(work / "model.keras", compile=False)
    metrics = evaluate(saved, validation, work / "predictions-validation.parquet", ATTENTION_INPUTS)
    history = json.loads((work / "history.json").read_text())
    np.testing.assert_allclose(metrics["win_log_loss"], history["val_loss"][epoch - 1], atol=2e-6, rtol=0)
    _write_json(work / "result.json", {**config, "selected_epoch": epoch,
                                       "trainable_parameters": fit.count_params(), "validation": metrics})


def fit_variant(split, variant):
    source = REFERENCE / f"seed_{split}"
    data = source / "data"
    settings = json.loads((source / "run/run.json").read_text())
    if (settings["seed"], settings["training_seasons"], settings["profile_timing"]) != (split, 9, "opening-fill"):
        raise ValueError(f"Unexpected reference settings at {source}")
    seed = split + 100 if variant == "0" else split
    config = dict(variant=variant, split_seed=split, training_seed=seed, epochs=settings["epochs"],
                  batch_size=settings["batch_size"], learning_rate=settings.get("learning_rate", .001),
                  data_manifest_sha256=sha256((data / "manifest.json").read_bytes()).hexdigest())
    parent = ARTIFACTS / "standalone" / f"variant_{variant}"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / f"seed_{split}"
    with (parent / f".seed_{split}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            result = json.loads((target / "result.json").read_text())
            if any(result[key] != value for key, value in config.items()):
                raise ValueError(f"Existing fit has a different configuration at {target}")
            return
        training, validation = [read_partition(data, part, ATTENTION_INPUTS) for part in ("train", "validation")]
        with TemporaryDirectory(dir=parent, prefix=f".fit-{split}-") as temporary:
            work = Path(temporary) / "checkpoint"
            work.mkdir()
            fit_checkpoint(variant, seed, training, validation, work, config)
            work.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--variant", choices=("0", "2", "7"), required=True)
    args = parser.parse_args()
    fit_variant(args.seed, args.variant)
