"""Fit both teammate scoring rules on a newly shuffled split with a chosen training seed."""

import argparse
from fcntl import LOCK_EX, flock
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from nba_lineup_demo.data.prepare import prepare
from nba_lineup_demo.models import ridge
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from nba_lineup_demo.train import _fit_attention, _write_json
from ..whole_game_attention_comparison import REFERENCE, evaluate, metrics, read_partition, score
from .analyze import attention_rows, summarize_attention
from .run import OUTPUT


REPLICATION = OUTPUT / "replication"


def prepare_split(seed):
    data = REPLICATION / f"split_{seed}/data"
    source = json.loads((REFERENCE / "seed_42/data/manifest.json").read_text())
    data.parent.mkdir(exist_ok=True, parents=True)
    with (data.parent / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not data.exists():
            prepare(source["raw_directory"], data, training_seasons=9, profile_timing="opening-fill",
                    profile_dirs=source["supplemental_profile_directories"], seed=seed)
    manifest = json.loads((data / "manifest.json").read_text())
    for key in ("eligible_games", "training_seasons", "profile_timing", "feature_names", "roster_width"):
        if manifest[key] != source[key]:
            raise ValueError(f"Unexpected {key} in {data}")
    if manifest["split_settings"]["seed"] != seed:
        raise ValueError(f"Unexpected split seed in {data}")
    return data


def run(split_seed, training_seed, arms=("original", "pre_norm")):
    data_dir = prepare_split(split_seed)
    destination = data_dir.parent / f"training_{training_seed}"
    destination.mkdir(exist_ok=True)
    with (destination / ".training.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not all((destination / arm / "metrics.json").is_file() for arm in arms):
            fit_arms(data_dir, destination, split_seed, training_seed, arms)


def fit_arms(data_dir, destination, split_seed, training_seed, arms):
    train, val, test = [read_partition(data_dir, split, ATTENTION_INPUTS)
                        for split in ("train", "validation", "test")]
    ids = np.concatenate([d["game_id"] for d in (train, val, test)])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate games within or across partitions")
    width = train["home"].shape[1]
    design = ridge.roster_difference(train)
    offsets, _ = ridge.crossfit_ridge(design, train["margin"], seed=split_seed)
    scale = ridge.fit_probability_scale(offsets, train["home_win"])
    frozen = ridge.build_ridge(width, *ridge.fit_ridge(design, train["margin"]), scale)
    train_inputs = {k: train[k] for k in ATTENTION_INPUTS}
    val_inputs = {k: val[k] for k in ATTENTION_INPUTS}
    train_inputs["ridge_offset"] = (scale * offsets)[:, None]
    val_inputs["ridge_offset"] = score(frozen, val, ridge.CORE_INPUTS)["logit"][:, None]
    for arm in arms:
        if (destination / arm / "metrics.json").is_file():
            continue
        print(f"Split {split_seed}, training seed {training_seed}, {arm}", flush=True)
        keras.utils.set_random_seed(training_seed)
        fit, export = build_ridge_coplay_attention(
            width, frozen, normalize_teammate_score_inputs=(arm == "pre_norm"),
            teammate_overlap_fraction=0.10 if arm == "overlap_10pct" else 0.0,
        )
        with TemporaryDirectory(dir=destination) as temporary:
            work = Path(temporary) / "fit"
            work.mkdir()
            epoch = _fit_attention(fit, train_inputs, val_inputs, train["home_win"].astype("float32")[:, None],
                                   val["home_win"].astype("float32")[:, None], work, 150, False, None, True,
                                   learning_rate=.001, batch_size=64)
            export.save(work / "model.keras")
            fitted = keras.saving.load_model(work / "model.keras", compile=False)
            correction = score(fitted, train, ATTENTION_INPUTS)["correction_logit"]
            results = {
                "split_seed": split_seed, "training_seed": training_seed, "arm": arm, "selected_epoch": epoch,
                "train": metrics({"logit": scale * offsets + correction}, train["home_win"]),
                "games": dict(train=len(train["game_id"]), validation=len(val["game_id"]), test=len(test["game_id"])),
            }
            for name, partition in (("validation", val), ("test", test)):
                results[name] = evaluate(fitted, partition, work / f"predictions-{name}.parquet", ATTENTION_INPUTS)
            results["test_attention"] = summarize_attention(*attention_rows(fitted, test))
            _write_json(work / "metrics.json", results)
            work.rename(destination / arm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-seed", type=int, required=True)
    p.add_argument("--training-seed", type=int, required=True)
    p.add_argument("--arms", nargs="+", choices=("original", "pre_norm", "overlap_10pct"),
                   default=("original", "pre_norm"))
    args = p.parse_args()
    run(args.split_seed, args.training_seed, args.arms)
