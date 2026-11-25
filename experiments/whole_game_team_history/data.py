"""Prepare time-safe whole-game inputs from only earlier completed games."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.whole_game_training_seasons.historical import DATA_HISTORICAL
from model.common import write_json


ROOT = Path(__file__).resolve().parent
RAW = ROOT.parents[1] / "project" / "data" / "raw_6seasons"
HISTORY_LENGTH = 10
ROTATION_LOOKBACK = 5
MIN_PRIOR_GAMES = 3
PARTITIONS = ("train", "dev", "test")


def game_cohort():
    tables = [pd.read_parquet(DATA_HISTORICAL / f"{name}_audit.parquet").sort_values("array_index")
              for name in PARTITIONS]
    games = pd.concat(tables, ignore_index=True)
    if (games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing
            or any(a.game_date.max() >= b.game_date.min() for a, b in zip(tables, tables[1:]))):
        raise ValueError("Require the audited whole-game cohort in strict chronological partitions")
    return games


def scaler(values):
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Require finite training features")
    center = values.mean(axis=0, dtype=np.float64)
    scale = values.std(axis=0, dtype=np.float64)
    return center, np.where(scale > 1e-6, scale, 1.)


def standardize(values, active, center, scale):
    result = np.zeros_like(values, dtype=np.float32)
    result[active] = ((values[active] - center) / scale).clip(-8., 8.)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite normalized features")
    return result


def verify_history(games, history):
    target_date = games.game_date.to_numpy()
    if history.source_rows.shape != history.mask.shape:
        raise ValueError("History source rows must align with the mask")
    for side, column in enumerate(("home_team_id", "away_team_id")):
        active = history.mask[:, side]
        target_rows, _ = np.where(active)
        source_rows = history.source_rows[:, side][active]
        if np.any(source_rows < 0) or np.any(target_date[source_rows] >= target_date[target_rows]):
            raise ValueError("Every recorded team game must precede its forecast date")
        expected_team = games[column].to_numpy()[target_rows]
        same_team = ((games.home_team_id.to_numpy()[source_rows] == expected_team)
                     | (games.away_team_id.to_numpy()[source_rows] == expected_team))
        if not same_team.all():
            raise ValueError("A forecast history included another team's game")


def prepare(output):
    from .history import build_team_history
    from .projection import build_pregame_projection, load_boxscore_statistics

    output = Path(output)
    games = game_cohort()
    boxscores = load_boxscore_statistics(pd.read_parquet(RAW / "boxscores" / "player_game_stats.parquet"))
    stints = pd.read_parquet(RAW / "stints" / "nba_5v5_stints.parquet")
    print(f"Building dated inputs for {len(games):,} games", flush=True)
    identifiers = games[["game_id", "game_date", "season", "home_team_id", "away_team_id"]]
    projection = build_pregame_projection(identifiers, boxscores, stints, recent_games=ROTATION_LOOKBACK,
                                         min_prior_games=MIN_PRIOR_GAMES)
    history = build_team_history(games, stints, length=HISTORY_LENGTH)
    verify_history(games, history)
    train = games.split.eq("train").to_numpy() & projection.eligible
    player_center, player_scale = scaler(np.concatenate((
        projection.home[train][projection.home_weights[train] > 0],
        projection.away[train][projection.away_weights[train] > 0],
    )))
    history_center, history_scale = scaler(history.values[train][history.mask[train]])
    players = {
        side: standardize(getattr(projection, side), getattr(projection, f"{side}_weights") > 0,
                          player_center, player_scale)
        for side in ("home", "away")
    }
    context = standardize(history.values, history.mask, history_center, history_scale)
    arrays = dict(**players, history=context, history_mask=history.mask,
                  **{key: getattr(projection, key) for key in (
                      "home_weights", "away_weights", "home_coplay", "away_coplay", "cross_coplay",
                      "home_player_ids", "away_player_ids")})
    output.mkdir(parents=True, exist_ok=True)
    counts, dates = {}, {}
    for name in PARTITIONS:
        rows = games.split.eq(name).to_numpy() & projection.eligible
        selected = games.loc[rows]
        counts[name] = len(selected)
        dates[name] = [selected.game_date.min().date().isoformat(), selected.game_date.max().date().isoformat()]
        np.savez(output / f"{name}.npz", **{key: value[rows] for key, value in arrays.items()},
                 margin=(selected.home_points - selected.away_points).to_numpy(np.float32),
                 game_ids=selected.game_id.to_numpy(dtype=str), source_indices=selected.source_cohort_index.to_numpy(),
                 game_dates=selected.game_date.to_numpy(dtype="datetime64[D]"))
    info = dict(eligible_counts=counts, date_bounds=dates, player_feature_names=list(projection.feature_names),
                history_feature_names=list(history.feature_names), history_length=HISTORY_LENGTH,
                rotation_lookback_games=ROTATION_LOOKBACK, min_prior_team_games=MIN_PRIOR_GAMES,
                weighted_half_life_games=4,
                source_notes=[
                    "Player profiles are measured per-game box-score summaries from earlier dates.",
                    "Projected rotations use the last five games for each team in the same season.",
                    "Projected teammate overlap aggregates past stints. Projected opponent overlap combines the two projected minute distributions.",
                    "The first three team games are used for history before forecasts begin.",
                ],
                normalization=dict(player_center=player_center.tolist(), player_scale=player_scale.tolist(),
                                   history_center=history_center.tolist(), history_scale=history_scale.tolist()),
                cohort_counts={name: int(games.split.eq(name).sum()) for name in PARTITIONS})
    write_json(output / "data.json", info)
    print(f"Prepared eligible games: {counts}", flush=True)
    return info
