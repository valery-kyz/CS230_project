"""Train the original game model with an assist-recipient loss on teammate head one."""

import argparse
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
from keras import ops
import numpy as np
import pandas as pd

from nba_lineup_demo.models import ridge
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import evaluate, read_partition
from ..whole_game_stint_aux.run import GameValidation
from ..whole_game_teammate_pre_norm.replicate import REPLICATION, prepare_split
from .labels import OUTPUT, TARGETS, dense_labels


SEEDS = (45, 46, 47)
WEIGHTS = (.02, .10)


def directory(seed, weight):
    return OUTPUT / f"seed_{seed}" / f"weight_{weight:g}"


def fit_view(fit):
    """Expose the existing head's scores with their time prior, before softmax/dropout."""
    bb = fit.get_layer("coplay_backbone")
    game = fit.input
    heads = []
    for side in ("home", "away"):
        active = game[f"{side}_weights"] > 0
        z = bb.projection(ops.where(ops.expand_dims(active, -1), game[side], 0.))
        _, d = bb.teammate((z, z, game[f"{side}_coplay"], active, active), training=False)
        logits = d["scaled_dot_products"][:, 0] + d["log_overlap_prior"]
        heads.append(ops.where(d["pair_mask"], logits, -1e9))
    return keras.Model(game, {"win": fit.output, "assist": ops.stack(heads, axis=1)})


def assist_loss(counts, logits):
    nll = -ops.sum(counts * ops.log_softmax(logits, axis=-1))
    return ops.divide_no_nan(nll, ops.sum(counts))


def train(seed, weights):
    data_dir = prepare_split(seed)
    train, val = [read_partition(data_dir, part, ATTENTION_INPUTS) for part in ("train", "validation")]
    pairs = pd.read_parquet(TARGETS / "pairs.parquet")
    counts = dense_labels(train, pd.read_parquet(data_dir / "rosters.parquet"), pairs)
    control = REPLICATION / f"split_{seed}/training_{seed}/original"
    frozen = keras.saving.load_model(control / "model.keras", compile=False).get_layer("ridge")
    offsets, _ = ridge.crossfit_ridge(ridge.roster_difference(train), train["margin"], seed=seed)
    scale = ridge.fit_probability_scale(offsets, train["home_win"])
    np.testing.assert_allclose(scale, frozen.get_layer("frozen_ridge").scale.numpy(), rtol=0, atol=1e-10)
    inputs = {k: train[k] for k in ATTENTION_INPUTS}
    inputs["ridge_offset"] = (scale * offsets)[:, None]
    labels = {"win": train["home_win"].astype("float32")[:, None], "assist": counts}
    for weight in weights:
        dest = directory(seed, weight)
        dest.parent.mkdir(exist_ok=True, parents=True)
        with (dest.parent / f".{dest.name}.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            if (dest / "validation.json").exists():
                continue
            with TemporaryDirectory(dir=dest.parent) as tmp:
                work = Path(tmp) / "fit"
                work.mkdir()
                keras.utils.set_random_seed(seed)
                fit, export = build_ridge_coplay_attention(train["home"].shape[1], frozen)
                joint = fit_view(fit)
                if {id(w) for w in joint.trainable_weights} != {id(w) for w in fit.trainable_weights}:
                    raise ValueError("Auxiliary view changed the architecture")
                joint.compile(optimizer=keras.optimizers.Adam(.001),
                              loss={"win": keras.losses.BinaryCrossentropy(from_logits=True), "assist": assist_loss},
                              loss_weights={"win": 1., "assist": weight})
                check = GameValidation(export, val, 64)
                initial = float(check.measure()["loss"])
                checkpoint = work / "best.weights.h5"
                joint.save_weights(checkpoint)
                print(f"Training seed {seed} weight {weight} with {int(counts.sum())} labeled assists", flush=True)
                history = joint.fit(inputs, labels, epochs=150, batch_size=64, verbose=2, callbacks=[
                    check,
                    keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min",
                                                    save_best_only=True, save_weights_only=True, initial_value_threshold=initial),
                    keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=20, min_delta=.0001),
                    keras.callbacks.TerminateOnNaN(),
                ]).history
                joint.load_weights(checkpoint)
                export.save(work / "model.keras")
                saved = keras.saving.load_model(work / "model.keras", compile=False)
                result = evaluate(saved, val, work / "predictions-validation.parquet", ATTENTION_INPUTS)
                losses = [initial, *history["val_loss"]]
                epoch = int(np.argmin(losses))
                np.testing.assert_allclose(result["win_log_loss"], losses[epoch], atol=1e-6, rtol=0)
                _write_json(work / "history.json", history)
                _write_json(work / "validation.json", dict(seed=seed, weight=weight, selected_epoch=epoch,
                                                           training_assists=int(counts.sum()), **result))
                work.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--weights", type=float, nargs="+", choices=WEIGHTS, default=WEIGHTS)
    args = p.parse_args()
    train(args.seed, args.weights)
