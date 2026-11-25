"""Measure how much weighted team history adds to a simple pregame ridge fit."""

import argparse
from pathlib import Path

import numpy as np

from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons.report import clustered_intervals
from experiments.whole_game_training_seasons.ridge_residual import win_scale
from model.common import write_json
from whole_game.models.train import roster_difference

from . import data as dataset
from .run import fit_linear, load


def design(data):
    age = (data.history_mask.sum(axis=2, keepdims=True) - 1 - np.arange(data.history.shape[2])).clip(min=0)
    weight = np.exp2(-age / 4.) * data.history_mask
    history = (data.history * weight[..., None]).sum(axis=2) / weight.sum(axis=2, keepdims=True).clip(min=1e-8)
    return np.column_stack((roster_difference(data), history[:, 0] - history[:, 1]))


def run(output):
    shared.check_frozen(output)
    train = load(output / "data", "train")
    x = design(train)
    oof = np.full(len(x), np.nan)
    for block in shared.read(output / "ridge_folds.json"):
        first, last = np.datetime64(block["predict_from"]), np.datetime64(block["predict_through"])
        prior = train.game_dates < first
        predicts = (train.game_dates >= first) & (train.game_dates <= last)
        coef, bias = fit_linear(x[prior], train.margin[prior])
        oof[predicts] = x[predicts] @ coef + bias
    valid = np.isfinite(oof)
    scale = win_scale(oof[valid], train.margin[valid] > 0)
    coef, bias = fit_linear(x, train.margin)
    np.savez(output / "ridge_with_history.npz", coefficient=coef, intercept=bias, scale=scale)
    report = {}
    for name in ("dev", "test"):
        data = load(output / "data", name)
        with np.load(output / "seed_42" / f"{name}_predictions.npz", allow_pickle=False) as saved:
            for key, expected in (("game_ids", data.game_ids), ("target_margin", data.margin),
                                  ("source_indices", data.source_indices)):
                np.testing.assert_array_equal(saved[key], expected)
            baseline = saved["ridge"]
        winner = data.margin > 0
        prediction = scale * (design(data) @ coef + bias)
        values = [np.column_stack(((score > 0) == winner, np.logaddexp(0., score) - winner * score))
                  for score in (baseline, prediction)]
        delta = values[1] - values[0]
        report[name] = dict(
            games=len(winner), metrics=["accuracy", "log_loss"], ridge=values[0].mean(axis=0).tolist(),
            ridge_with_history=values[1].mean(axis=0).tolist(), change=delta.mean(axis=0).tolist(),
            paired=clustered_intervals(data.game_ids, delta),
        )
        np.savez_compressed(output / f"linear_history_{name}_predictions.npz", game_ids=data.game_ids,
                            source_indices=data.source_indices, target_margin=data.margin,
                            ridge=baseline, ridge_with_history=prediction)
    write_json(output / "linear_history_control.json", report)
    shared.check_frozen(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=dataset.ROOT / "outputs" / "chronological")
    run(parser.parse_args().output)
