"""Evaluate the retrained 90/10 teammate blend against its matched original checkpoints."""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import evaluate, read_partition
from ..whole_game_score_initialization.analyze import METRICS, read_predictions
from ..whole_game_training_seasons.report import clustered_intervals
from .forward import build_panel, load_panel
from .replicate import REPLICATION
from .replication_report import SEEDS, paired_deltas


def verify_test_blend(model, test):
    """Check the fixed floor on every eligible edge and measure the learned component."""
    backbone = model.get_layer("coplay_backbone")
    if backbone.teammate.overlap_weight_fraction != .1 or backbone.opponent.overlap_weight_fraction != 0.:
        raise ValueError("Unexpected overlap blend in saved checkpoint")
    peaks = []
    for start in range(0, len(test["game_id"]), 64):
        inputs = {k: test[k][start:start + 64] for k in ATTENTION_INPUTS}
        details = inspect_attention(model, inputs)
        for side in ("home", "away"):
            direction = details[f"{side}_teammate"]
            mask = np.asarray(direction["pair_mask"])
            seconds = np.where(mask, inputs[f"{side}_coplay"], 0.)
            totals = seconds.sum(axis=-1, keepdims=True)
            prior = seconds / np.where(totals > 0, totals, 1.)
            weights = np.asarray(direction["attention_weights"])
            if np.any(weights + 1e-7 < .1 * prior[:, None]) or np.any((weights <= 0) & mask[:, None]):
                raise ValueError("Eligible teammate received less than its fixed time share")
            learned = (weights - .1 * prior[:, None]) / .9
            peaks.append(learned.max(-1).transpose(0, 2, 1)[mask.sum(-1) >= 2].ravel())
    return float(np.mean(np.concatenate(peaks), dtype=float))


def main():
    panel = load_panel()
    results = {}
    changes = {s: [] for s in ("validation", "test", "forward")}
    for seed in SEEDS:
        split = REPLICATION / f"split_{seed}"
        training = split / f"training_{seed}"
        test = read_partition(split / "data", "test", ATTENTION_INPUTS)
        forward, _ = build_panel(split / "data", *panel)
        results[seed] = {}
        for arm in ("original", "overlap_10pct"):
            path = training / arm
            run = json.loads((path / "metrics.json").read_text())
            if (run["split_seed"], run["training_seed"], run["arm"]) != (seed, seed, arm):
                raise ValueError(f"Unmatched model in {path}")
            forward_file = path / "predictions-forward.parquet"
            if arm == "original" and forward_file.exists():
                saved = read_predictions(forward_file).reindex(forward["game_id"])
                np.testing.assert_array_equal(saved.home_win, forward["home_win"])
                run["forward"] = saved[list(METRICS)].mean().to_dict()
            else:
                model = keras.saving.load_model(path / "model.keras", compile=False)
                if arm == "overlap_10pct":
                    run["test_attention"]["learned_component_mean_top_weight"] = verify_test_blend(model, test)
                run["forward"] = evaluate(model, forward, forward_file, ATTENTION_INPUTS)
            results[seed][arm] = run
        for partition in changes:
            first, second = [read_predictions(training / arm / f"predictions-{partition}.parquet")
                             for arm in ("original", "overlap_10pct")]
            changes[partition].append(paired_deltas(first, second))
    paired = {}
    for partition, frames in changes.items():
        delta = pd.concat(frames)
        paired[partition] = {
            "blend_minus_original": delta.mean().to_dict(),
            **clustered_intervals(delta.index.to_numpy(), delta.to_numpy(), draws=4000),
        }
    mean = {}
    for arm in ("original", "overlap_10pct"):
        runs = [row[arm] for row in results.values()]
        mean[arm] = {s: pd.DataFrame([r[s] for r in runs]).mean().to_dict() for s in ("train", *changes)}
        stats = pd.DataFrame([r["test_attention"] for r in runs])
        attention = {k: int(stats[k].sum()) for k in ("multi_key_head_rows", "player_appearances", "no_incoming_weight")}
        for k in ("mean_top_weight", "rows_over_99pct", "learned_component_mean_top_weight"):
            if k in stats:
                attention[k] = float(np.average(stats[k], weights=stats.multi_key_head_rows))
        mean[arm]["test_attention"] = attention
    _write_json(Path(__file__).with_name("blend_retrained.json"), {"means": mean, "paired": paired, "per_seed": results})


if __name__ == "__main__":
    main()
