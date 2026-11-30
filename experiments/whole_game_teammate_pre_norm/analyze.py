"""Compare prediction quality and the top two eligible teammate scores."""

from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, read_partition
from ..whole_game_score_initialization.analyze import METRICS, read_predictions
from ..whole_game_training_seasons.report import clustered_intervals
from .run import MODEL, OUTPUT


def attention_rows(model, data):
    gaps, peaks = [], []
    zero_incoming = player_count = 0
    for start in range(0, len(data["game_id"]), 64):
        inputs = {name: data[name][start:start + 64] for name in ATTENTION_INPUTS}
        diagnostics = inspect_attention(model, inputs)
        for side in ("home", "away"):
            direction = diagnostics[f"{side}_teammate"]
            mask = np.asarray(direction["pair_mask"])
            weights = np.asarray(direction["attention_weights"])
            active = inputs[f"{side}_weights"] > 0
            np.testing.assert_array_equal(mask.any(-1), active)
            np.testing.assert_allclose(weights.sum(-1), np.broadcast_to(active[:, None], weights.shape[:-1]),
                                       rtol=0, atol=1e-6)
            np.testing.assert_array_equal(np.where(mask[:, None], 0, weights), 0)
            zero_incoming += int(((weights.max(axis=(1, 2)) == 0) & active).sum())
            player_count += int(active.sum())
            logits = np.asarray(direction["scaled_dot_products"]) + np.asarray(direction["log_overlap_prior"])[:, None]
            ordered = np.sort(np.where(mask[:, None], logits, -np.inf), axis=-1)
            multiple = mask.sum(-1) >= 2
            top_two = ordered.transpose(0, 2, 1, 3)[multiple][:, :, -2:]
            gaps.append((top_two[:, :, 1] - top_two[:, :, 0]).ravel())
            peaks.append(weights.max(-1).transpose(0, 2, 1)[multiple].ravel())
    return np.concatenate(gaps), np.concatenate(peaks), zero_incoming, player_count


def summarize_attention(gaps, peaks, zero_incoming, player_count):
    return {
        "multi_key_head_rows": len(gaps), "median_top_two_logit_gap": float(np.median(gaps)),
        "p90_top_two_logit_gap": float(np.quantile(gaps, .9)),
        "mean_top_weight": float(np.mean(peaks, dtype=float)),
        "rows_over_99pct": float((peaks > .99).mean()), "player_appearances": player_count,
        "no_incoming_weight": zero_incoming,
    }


def edwards_example(model, data, roster):
    game_id = "0022301098"  # Houston at Minnesota, 2024-04-02, held out in seed 42
    (row,) = np.flatnonzero(data["game_id"] == game_id)
    inputs = {name: data[name][row:row + 1] for name in ATTENTION_INPUTS}
    players = roster.query("game_id == @game_id and side == 'home'").set_index("player_id").slot
    direction = inspect_attention(model, inputs)["home_teammate"]
    weights = np.asarray(direction["attention_weights"])[0, :, players.loc[1630162], :]
    slots = players.reset_index().set_index("slot").player_id
    return {
        "game_id": game_id, "head_order": [1, 2, 3, 4],
        "edwards_weight_on_alexander_walker": weights[:, players.loc[1629638]].tolist(),
        "edwards_top_player_id": slots.loc[weights.argmax(-1)].tolist(),
        "edwards_top_weight": weights.max(-1).tolist(),
    }


def main():
    per_seed, aggregate, test_deltas = {}, {"original": [], "pre_norm": []}, []
    for seed in (42, 43, 44):
        ref = REFERENCE / f"seed_{seed}"
        directories = {"original": ref / "run/ridge_coplay_attention",
                       "pre_norm": OUTPUT / f"seed_{seed}" / MODEL}
        results = {variant: {} for variant in directories}
        for split in ("validation", "test"):
            frames = {name: read_predictions(path / f"predictions-{split}.parquet")
                      for name, path in directories.items()}
            original, normalized = frames["original"], frames["pre_norm"]
            pd.testing.assert_index_equal(original.index, normalized.index)
            np.testing.assert_array_equal(original.home_win, normalized.home_win)
            np.testing.assert_allclose(original.base_logit, normalized.base_logit, rtol=0, atol=1e-9)
            for name, frame in frames.items():
                results[name][split] = frame[list(METRICS)].mean().to_dict()
            if split == "test":
                test_deltas.append(normalized[list(METRICS)] - original[list(METRICS)])
        data = read_partition(ref / "data", "test", ATTENTION_INPUTS)
        for name, directory in directories.items():
            model = keras.saving.load_model(directory / "model.keras", compile=False)
            rows = attention_rows(model, data)
            results[name]["test_attention"] = summarize_attention(*rows)
            aggregate[name].append(rows)
            if seed == 42:
                results[name]["example"] = edwards_example(model, data, pd.read_parquet(ref / "data/rosters.parquet"))
        per_seed[seed] = results
    summary = {}
    for name, rows in aggregate.items():
        gaps, peaks, zeros, counts = zip(*rows)
        summary[name] = {
            split: pd.DataFrame([r[name][split] for r in per_seed.values()]).mean().to_dict()
            for split in ("validation", "test")
        }
        summary[name]["test_attention"] = summarize_attention(np.concatenate(gaps), np.concatenate(peaks),
                                                             sum(zeros), sum(counts))
    changes = pd.concat(test_deltas)
    intervals = clustered_intervals(changes.index, changes.to_numpy(), draws=4000)
    _write_json(Path(__file__).with_name("summary.json"),
                {"summary": summary, "test_pre_norm_minus_original": intervals, "per_seed": per_seed})


if __name__ == "__main__":
    main()
