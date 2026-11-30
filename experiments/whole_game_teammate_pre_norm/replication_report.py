"""Measure generalization, seed sensitivity and later-season performance of the paired fits."""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models import ridge
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import evaluate, metrics, read_partition, score
from ..whole_game_score_initialization.analyze import METRICS, read_predictions
from ..whole_game_teammate_qk_norm.analyze_scales import compare_heads, inspect_split
from ..whole_game_training_seasons.report import clustered_intervals
from .forward import build_panel, load_panel
from .replicate import REPLICATION


SEEDS = (45, 46, 47)
ARMS = ("original", "pre_norm")


def recent_training(data_dir, games, seed):
    train = read_partition(data_dir, "train", ATTENTION_INPUTS)
    train_games = games.query("partition == 'train'").sort_values("row")
    np.testing.assert_array_equal(train_games.game_id, train["game_id"])
    same_seasons = games.loc[games.partition.eq("test"), "season"].unique()
    recent = train_games.season.isin(same_seasons).to_numpy()
    design = ridge.roster_difference(train)
    margins, _ = ridge.crossfit_ridge(design, train["margin"], seed)
    offsets = ridge.fit_probability_scale(margins, train["home_win"]) * margins
    return {k: v[recent] for k, v in train.items()}, offsets[recent]


def paired_deltas(first, second):
    pd.testing.assert_index_equal(first.index, second.index)
    np.testing.assert_array_equal(first.home_win, second.home_win)
    np.testing.assert_allclose(first.base_logit, second.base_logit, atol=1e-9, rtol=0)
    return second[list(METRICS)] - first[list(METRICS)]


def main():
    games, profiles = load_panel()
    per_seed, primary_changes = {}, {split: [] for split in ("validation", "test", "forward")}
    picks = {arm: {} for arm in ARMS}
    for split_seed in SEEDS:
        base = REPLICATION / f"split_{split_seed}"
        data_dir = base / "data"
        recent, offsets = recent_training(data_dir, pd.read_parquet(data_dir / "games.parquet"), split_seed)
        forward, coverage = build_panel(data_dir, games, profiles)
        if split_seed == SEEDS[0]:
            heldout = {split: read_partition(data_dir, split, ATTENTION_INPUTS) for split in ("validation", "test")}
            roster = pd.read_parquet(data_dir / "rosters.parquet").pivot(
                index=["game_id", "side"], columns="slot", values="player_id")
            slots = roster.reindex(columns=range(recent["home"].shape[1])).fillna(-1).astype("int64")
        for training_seed in SEEDS if split_seed == SEEDS[0] else (split_seed,):
            arms = {}
            frames = {}
            for arm in ARMS:
                path = base / f"training_{training_seed}" / arm
                run = json.loads((path / "metrics.json").read_text())
                history = json.loads((path / "history.json").read_text())
                if (run["split_seed"], run["training_seed"], run["arm"]) != (split_seed, training_seed, arm):
                    raise ValueError(f"Unexpected experiment settings in {path}")
                model = keras.saving.load_model(path / "model.keras", compile=False)
                correction = score(model, recent, ATTENTION_INPUTS)["correction_logit"]
                run["recent_train"] = metrics({"logit": offsets + correction}, recent["home_win"])
                run["games"]["recent_train"] = len(offsets)
                run["last_epoch_train_loss_with_dropout"] = history["loss"][-1]
                run["last_epoch_validation_loss"] = history["val_loss"][-1]
                run["epochs_run"] = len(history["loss"])
                run["forward"] = evaluate(model, forward, path / "predictions-forward.parquet", ATTENTION_INPUTS)
                frames[arm] = {name: read_predictions(path / f"predictions-{name}.parquet") for name in primary_changes}
                out = frames[arm]["forward"]
                run["forward_ridge_only"] = metrics({"logit": out.base_logit}, out.home_win)
                for name, frame in frames[arm].items():
                    np.testing.assert_allclose([run[name][k] for k in METRICS], frame[list(METRICS)].mean(),
                                               rtol=0, atol=1e-9)
                if split_seed == SEEDS[0]:
                    for name, part in heldout.items():
                        picks[arm][training_seed, name], _ = inspect_split(model, part, slots)
                arms[arm] = run
            for name in primary_changes:
                diff = paired_deltas(frames["original"][name], frames["pre_norm"][name])
                if split_seed == training_seed:
                    primary_changes[name].append(diff)
            per_seed[f"{split_seed}/{training_seed}"] = arms
    primary = [per_seed[f"{s}/{s}"] for s in SEEDS]
    differences = {}
    for name, frames in primary_changes.items():
        data = pd.concat(frames)
        differences[name] = dict(
            pre_norm_minus_original=data.mean().to_dict(),
            **clustered_intervals(data.index.to_numpy(), data.to_numpy(), draws=4000))
    summary = {arm: {name: pd.DataFrame([pair[arm][name] for pair in primary]).mean().to_dict()
                     for name in ("train", "recent_train", "validation", "test", "forward", "forward_ridge_only")}
               for arm in ARMS}
    _write_json(Path(__file__).with_name("replication.json"), {
        "fresh_splits": list(SEEDS), "fixed_split_for_training_repeats": SEEDS[0],
        "forward_games": len(games), "forward_minutes_with_prior_profile": coverage,
        "means_fresh_splits": summary, "paired_fresh_splits": differences,
        "fixed_split_head_agreement": {arm: compare_heads(picks[arm], SEEDS) for arm in ARMS},
        "per_split_and_training_seed": per_seed,
    })


if __name__ == "__main__":
    main()
