"""Build training-only stint residuals from the archived roster slots."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_ridge_pairs.ridge import crossfit_ridge, mean_feature_difference


MIN_STINT_SECONDS = 20.0
FOLDS = 5
DESIGN_BATCH_SIZE = 2048
SIDES = ("home", "away")


def _training_rosters(data_dir, training):
    game_ids = np.asarray(training["game_id"], dtype=str)
    games = pd.read_parquet(
        data_dir / "games.parquet", columns=["game_id", "row"], filters=[("partition", "=", "train")],
    ).sort_values("row")
    if not (np.array_equal(games["game_id"].to_numpy(), game_ids)
            and np.array_equal(games["row"].to_numpy(), np.arange(len(game_ids)))
            and len(np.unique(game_ids)) == len(game_ids)):
        raise ValueError("Training game IDs must match the archived training partition and row order.")

    rosters = pd.read_parquet(
        data_dir / "rosters.parquet", columns=["game_id", "side", "slot", "player_id", "weight"],
        filters=[("game_id", "in", game_ids.tolist())],
    ).sort_values("slot")
    groups = dict(tuple(rosters.groupby(["game_id", "side"], sort=False)))
    slots = []
    for row, game_id in enumerate(game_ids):
        game_slots = {}
        for side in SIDES:
            roster = groups.get((game_id, side))
            if roster is None:
                raise ValueError(f"Missing archived {side} roster for training game {game_id}.")
            expected_weights = training[f"{side}_weights"][row]
            if (not np.array_equal(roster["slot"].to_numpy(), np.arange(len(roster)))
                    or not np.array_equal(roster["weight"].to_numpy(dtype=np.float32),
                                          expected_weights[:len(roster)])
                    or np.any(expected_weights[len(roster):] != 0)
                    or roster["player_id"].duplicated().any()):
                raise ValueError(f"Invalid archived {side} roster slots for training game {game_id}.")
            game_slots[side] = {str(player_id): slot for slot, player_id in enumerate(roster["player_id"])}
        slots.append(game_slots)
    return game_ids, slots


def _read_stints(snapshot_dir, game_id, slots, expected_margin):
    with (snapshot_dir / "games" / f"{game_id}.json").open() as file:
        game = json.load(file)
    if game["id"] != game_id or game["home_score"] - game["away_score"] != expected_margin:
        raise ValueError(f"Snapshot scores do not match archived training game {game_id}.")
    for side in SIDES:
        if list(slots[side]) != [str(player["id"]) for player in game[side]]:
            raise ValueError(f"Snapshot {side} roster order differs for training game {game_id}.")

    # The snapshot stores clock tenths as decimal seconds. Compare the integer
    # clock values so a 20.0-second stint always meets the cutoff.
    minimum_tenths = round(10 * MIN_STINT_SECONDS)
    kept = []
    for stint in game["stints"]:
        duration_tenths = round(10 * stint["end_seconds"]) - round(10 * stint["start_seconds"])
        if duration_tenths < minimum_tenths:
            continue
        lineups = []
        for side in SIDES:
            lineup = [str(player) for player in stint[side]]
            if len(lineup) != 5 or len(set(lineup)) != 5 or not set(lineup).issubset(slots[side]):
                raise ValueError(f"Invalid {side} stint lineup in training game {game_id}.")
            lineups.append([slots[side][player] for player in lineup])
        margin = stint["home_points"] - stint["away_points"]
        kept.append((lineups[0], lineups[1], duration_tenths / 600, margin))
    return kept, len(game["stints"])


def prepare_targets(data_dir, training, snapshot_dir, seed):
    """Return padded lineup slots, exposures and out-of-fold point residuals."""
    data_dir, snapshot_dir = Path(data_dir), Path(snapshot_dir)
    game_ids, rosters = _training_rosters(data_dir, training)
    by_game = []
    full_stint_count = 0
    for game_id, roster, margin in zip(game_ids, rosters, training["margin"], strict=True):
        stints, count = _read_stints(snapshot_dir, game_id, roster, margin)
        by_game.append(stints)
        full_stint_count += count

    width = max(map(len, by_game), default=0)
    if not width:
        raise ValueError("No eligible training stints in the snapshot.")
    shape = (len(game_ids), width)
    home_lineup = np.zeros((*shape, 5), dtype=np.int32)
    away_lineup = np.zeros_like(home_lineup)
    minutes = np.zeros(shape, dtype=np.float32)
    margins = np.zeros_like(minutes)
    for row, stints in enumerate(by_game):
        if stints:
            home, away, exposure, outcomes = zip(*stints, strict=True)
            subset = slice(0, len(stints))
            home_lineup[row, subset] = home
            away_lineup[row, subset] = away
            minutes[row, subset] = exposure
            margins[row, subset] = outcomes
    del by_game

    game_rows, stint_columns = np.nonzero(minutes)
    exposure = minutes[game_rows, stint_columns]
    observed = margins[game_rows, stint_columns]
    design = np.empty((len(game_rows), training["home"].shape[-1]), dtype=np.float32)
    for start in range(0, len(game_rows), DESIGN_BATCH_SIZE):
        batch = slice(start, start + DESIGN_BATCH_SIZE)
        rows, columns = game_rows[batch], stint_columns[batch]
        design[batch] = mean_feature_difference(
            training["home"][rows[:, None], home_lineup[rows, columns]],
            training["away"][rows[:, None], away_lineup[rows, columns]],
        )
    rates, folds, penalties = crossfit_ridge(
        design, observed, exposure, game_ids[game_rows], seed=seed, folds=FOLDS,
    )
    margin_residual = np.zeros_like(minutes)
    residuals = observed - exposure * rates
    if not np.isfinite(residuals).all():
        raise ValueError("Nonfinite cross-fitted stint targets.")
    margin_residual[game_rows, stint_columns] = residuals
    stats = {
        "training_games": len(game_ids),
        "games_with_stint_targets": int(np.count_nonzero(minutes.any(axis=1))),
        "training_stints": full_stint_count,
        "retained_stints": len(game_rows),
        "min_stint_seconds": MIN_STINT_SECONDS,
        "max_stints_per_game": width,
        "fold_stints": np.bincount(folds, minlength=FOLDS).tolist(),
        "fold_ridge_penalties": penalties,
        "oof_margin_mae": float(np.abs(residuals).mean()),
    }
    return {
        "home_lineup": home_lineup,
        "away_lineup": away_lineup,
        "minutes": minutes,
        "margin_residual": margin_residual,
    }, stats
