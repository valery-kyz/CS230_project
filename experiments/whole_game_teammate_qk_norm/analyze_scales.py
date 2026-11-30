"""Compare teammate scales, attention rows and held-out player choices across seeds."""

import argparse
from itertools import combinations, permutations
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.attention import HEADS
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, archived_predictions, metrics, read_partition
from .model import model_ids


def inspect_split(model, data, roster):
    """Track outgoing weights for active queries and incoming top picks by player ID."""
    picks = []
    players = rows = zero_rows = never_top = multi_key_rows = over_99 = 0
    self_over_99 = all_heads_self_over_99 = no_incoming_weight = 0
    peak_total = max_sum_error = 0.
    for start in range(0, len(data["game_id"]), 64):
        batch = slice(start, start + 64)
        inputs = {key: data[key][batch] for key in ATTENTION_INPUTS}
        game_ids = data["game_id"][batch]
        details = inspect_attention(model, inputs)
        for side in ("home", "away"):
            direction = details[f"{side}_teammate"]
            weights = np.asarray(direction["attention_weights"])
            mask = np.asarray(direction["pair_mask"])
            ids = roster.xs(side, level="side").reindex(game_ids).to_numpy()
            active = inputs[f"{side}_weights"] > 0
            np.testing.assert_array_equal(ids >= 0, active)
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("Invalid teammate weights")
            if np.any(np.where(mask[:, None], 0, weights)):
                raise ValueError("Ineligible players received weight")
            sums = weights.sum(axis=-1)
            max_sum_error = max(max_sum_error, float(np.abs(sums - mask.any(-1)[:, None]).max()))
            rows += HEADS * int(active.sum())
            zero_rows += np.count_nonzero((sums == 0) & active[:, None])
            multi = mask.sum(-1) >= 2
            peaks = weights.max(-1).transpose(0, 2, 1)[multi]
            self_weights = weights.diagonal(axis1=2, axis2=3).transpose(0, 2, 1)[multi]
            self_over_99 += np.count_nonzero(self_weights > .99)
            all_heads_self_over_99 += np.count_nonzero((self_weights > .99).all(axis=1))
            no_incoming_weight += np.count_nonzero((weights.max(axis=(1, 2)) == 0) & active)
            multi_key_rows += peaks.size
            over_99 += np.count_nonzero(peaks > .99)
            peak_total += peaks.sum(dtype=float)

            top = np.take_along_axis(ids[:, None, :], weights.argmax(-1), axis=2)
            for game_roster, is_active, has_keys, top_ids in zip(ids, active, mask.any(-1), top, strict=True):
                eligible_ids = game_roster[is_active]
                players += len(eligible_ids)
                never_top += np.count_nonzero(~np.isin(eligible_ids, top_ids[:, has_keys]))
            games, slots = np.nonzero(multi)
            index = pd.MultiIndex.from_arrays([game_ids[games], [side] * len(games), ids[games, slots]])
            picks.append(pd.DataFrame(top.transpose(0, 2, 1)[multi], index=index))
    choices = pd.concat(picks, verify_integrity=True)
    return choices, {
        "active_player_head_rows": rows, "zero_rows": int(zero_rows),
        "max_row_sum_error": max_sum_error, "player_game_appearances": players,
        "never_top_in_any_head": int(never_top), "multi_key_head_rows": multi_key_rows,
        "no_incoming_weight_in_any_head": int(no_incoming_weight),
        "multi_key_head_rows_over_99pct_self": int(self_over_99),
        "multi_key_players_over_99pct_self_in_all_heads": int(all_heads_self_over_99),
        "fraction_peak_above_99pct": float(over_99 / multi_key_rows),
        "mean_peak_weight": float(peak_total / multi_key_rows),
    }


def agreement(first, second):
    left, right = first.align(second, join="inner", axis=0)
    if left.empty:
        raise ValueError("Seed pair has no common eligible player rows")
    matches = left.to_numpy()[:, :, None] == right.to_numpy()[:, None, :]
    return matches.mean(axis=0), len(left), left.index.get_level_values(0).nunique()


def compare_heads(picks, seeds):
    results = []
    for a, b in combinations(seeds, 2):
        validation, _, val_games = agreement(picks[a, "validation"], picks[b, "validation"])
        # Head labels are interchangeable. Choose their assignment on validation games.
        perm = max(permutations(range(HEADS)), key=lambda order: validation[range(HEADS), order].sum())
        test, count, games = agreement(picks[a, "test"], picks[b, "test"])
        results.append({
            "seeds": [a, b], "validation_games_for_alignment": val_games,
            "test_games": games, "test_player_rows": count, "head_mapping": [h + 1 for h in perm],
            "matched_top_player_agreement": float(test[range(HEADS), perm].mean()),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True, help="Root of fixed- and learned-scale runs")
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(args.seeds))
    fixed_id = model_ids(True)[1]
    learned_id = model_ids(True, True)[1]
    result, picks = {}, {}
    for seed in seeds:
        ref = args.reference / f"seed_{seed}"
        locations = {
            "original": ref / "run" / "ridge_coplay_attention",
            "fixed": args.output_dir / "fixed-scales/observed" / f"seed_{seed}" / fixed_id,
            "learned": args.output_dir / "learned-scales/observed" / f"seed_{seed}" / learned_id,
        }
        roster = pd.read_parquet(ref / "data/rosters.parquet").pivot(
            index=["game_id", "side"], columns="slot", values="player_id",
        )
        data = {split: read_partition(ref / "data", split, ATTENTION_INPUTS) for split in ("validation", "test")}
        width = data["test"]["home_weights"].shape[1]
        slots = roster.reindex(columns=range(width)).fillna(-1).astype("int64")
        for variant, directory in locations.items():
            model = keras.saving.load_model(directory / "model.keras", compile=False, safe_mode=True)
            run = {}
            if variant == "learned":
                layer = model.get_layer("coplay_backbone").teammate
                run["scales"] = np.exp(layer.log_head_scales.numpy()).tolist()
            for split, partition in data.items():
                saved = archived_predictions(directory.parent, directory.name, split, partition)
                choices, stats = inspect_split(model, partition, slots)
                picks.setdefault(variant, {})[seed, split] = choices
                run[split] = {**metrics(saved, partition["home_win"]), **stats}
            result.setdefault(variant, {})[seed] = run
    comparisons = {variant: compare_heads(frames, seeds) for variant, frames in picks.items()}
    path = args.output_dir / "learned-scales/summary.json"
    _write_json(path, {"per_seed": result, "cross_seed": comparisons})
    print(path)


if __name__ == "__main__":
    main()
