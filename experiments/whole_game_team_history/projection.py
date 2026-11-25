"""Project player inputs and co-play from strictly prior calendar dates."""

from collections import defaultdict, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
OLDER_CACHE = ROOT / "project/data/raw_6seasons/boxscores/cache"
RECENT_BOXSCORES = ROOT / "data_engineering/outputs/player_game_stats/player_game_stats.parquet"
TRADITIONAL_STAT_COLUMNS = {
    "fieldGoalsMade": "fgm",
    "fieldGoalsAttempted": "fga",
    "threePointersMade": "fg3m",
    "threePointersAttempted": "fg3a",
    "freeThrowsMade": "ftm",
    "freeThrowsAttempted": "fta",
    "reboundsOffensive": "oreb",
    "reboundsDefensive": "dreb",
    "assists": "ast",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
    "foulsPersonal": "pf",
    "plusMinusPoints": "plus_minus",
}
PLAYER_GAME_KEYS = ["game_id", "team_id", "player_id"]
GAME_SECONDS = 48 * 60


class PregameProjection(NamedTuple):
    home: np.ndarray
    away: np.ndarray
    home_weights: np.ndarray
    away_weights: np.ndarray
    home_coplay: np.ndarray
    away_coplay: np.ndarray
    cross_coplay: np.ndarray
    home_player_ids: np.ndarray
    away_player_ids: np.ndarray
    eligible: np.ndarray
    feature_names: tuple[str, ...]


def load_boxscore_statistics(raw_boxscores, *, older_cache=OLDER_CACHE, recent_boxscores=RECENT_BOXSCORES):
    """Join observed traditional stats from the archived box scores across all six seasons."""
    keys = dict(zip(("gameId", "teamId", "personId"), PLAYER_GAME_KEYS))
    paths = sorted(Path(older_cache).glob("*/*_boxscore_traditional.parquet"))
    if not paths:
        raise FileNotFoundError(f"No older traditional box scores in {older_cache}")
    older = pq.read_table(paths, columns=[*keys, "points", *TRADITIONAL_STAT_COLUMNS],
                          partitioning=None).to_pandas()
    older = older.rename(columns={**keys, **TRADITIONAL_STAT_COLUMNS, "points": "boxscore_points"})
    stats = list(TRADITIONAL_STAT_COLUMNS.values())
    recent = pd.read_parquet(recent_boxscores, columns=[*PLAYER_GAME_KEYS, "pts", *stats])
    recent = recent.rename(columns={"pts": "boxscore_points"})
    rich = pd.concat([older, recent], ignore_index=True)
    enriched = raw_boxscores.merge(rich, on=PLAYER_GAME_KEYS, how="left", validate="one_to_one", sort=False)
    active = enriched.minutes_seconds.gt(0)
    if not enriched.loc[active, "boxscore_points"].eq(enriched.loc[active, "pts"]).all():
        raise ValueError("Traditional box-score coverage or points disagree for an active player")
    values = enriched.loc[active, stats].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("An active box score is missing a traditional stat")
    enriched.loc[~active, stats] = enriched.loc[~active, stats].fillna(0)
    return enriched.drop(columns="boxscore_points")


class Rotation(NamedTuple):
    players: np.ndarray
    shares: np.ndarray
    pair_players: np.ndarray
    pair_seconds: np.ndarray


def _stint_matrices(stints):
    """Map a played team-game to its historical teammate-overlap matrix."""
    columns = {
        side: [f"{side}_player_{slot}_id" for slot in range(1, 6)]
        for side in ("home", "away")
    }
    compact = stints[["game_id", "duration_seconds", "home_team_id", "away_team_id",
                      *columns["home"], *columns["away"]]]
    result = {}
    for game_id, game in compact.loc[compact.duration_seconds.gt(0)].groupby("game_id", sort=False):
        seconds = game.duration_seconds.to_numpy(dtype=float)
        clock = seconds * (GAME_SECONDS / seconds.sum())
        for side, player_columns in columns.items():
            lineup = game[player_columns].to_numpy(dtype=np.int64)
            team = int(game[f"{side}_team_id"].iat[0])
            players, positions = np.unique(lineup, return_inverse=True)
            indicators = np.zeros((len(lineup), len(players)))
            indicators[np.arange(len(lineup))[:, None], positions.reshape(lineup.shape)] = 1.
            result[str(game_id), team] = players, (indicators.T * clock) @ indicators
    return result


def _bounded_shares(exposure):
    """Renormalize selected players to 240 minutes with at most 48 per player."""
    shares = exposure / exposure.sum()
    fixed = shares > .2 + 1e-12
    while fixed.any():
        shares[fixed] = .2
        remaining = 1. - shares[fixed].sum()
        shares[~fixed] = exposure[~fixed] * (remaining / exposure[~fixed].sum())
        updated = shares > .2 + 1e-12
        if not updated.any():
            break
        fixed |= updated
    return shares


def _team_projection(recent, latest_team, season, team, roster_size):
    """Estimate a rotation from exponentially weighted previous team games."""
    if not recent:
        return None
    exposure = defaultdict(float)
    recency = np.power(.75, np.arange(len(recent) - 1, -1, -1))
    for game, mass in zip(recent, recency):
        for player, fraction in zip(game.players, game.shares):
            if latest_team[season, player] == team:
                exposure[player] += mass * fraction
    if len(exposure) < 5:
        return None
    players = np.array(sorted(exposure, key=lambda player: (-exposure[player], player))[:roster_size])
    shares = _bounded_shares(np.array([exposure[player] for player in players]))
    player_seconds = GAME_SECONDS * 5 * shares

    overlap = np.zeros((len(players), len(players)))
    for game, mass in zip(recent, recency):
        positions = np.searchsorted(game.pair_players, players)
        safe = np.minimum(positions, len(game.pair_players) - 1)
        slots = np.flatnonzero(game.pair_players[safe] == players)
        match = positions[slots]
        overlap[np.ix_(slots, slots)] += mass * game.pair_seconds[np.ix_(match, match)]
    overlap /= recency.sum()
    lower = np.maximum(player_seconds[:, None] + player_seconds[None, :] - GAME_SECONDS, 0.)
    upper = np.minimum(player_seconds[:, None], player_seconds[None, :])
    overlap = np.clip(overlap, lower, upper)
    np.fill_diagonal(overlap, player_seconds)
    return players, shares, overlap


def _profile(totals, count_columns):
    games, minutes, starts = totals[:3]
    counts = totals[3:]
    # Limit the rate of a player with only a brief prior appearance.
    values = [*(counts * (36 / max(36, minutes))), minutes / games, starts / games, np.log1p(games)]
    if "fga" in count_columns:
        statistics = dict(zip(count_columns, counts))
        for makes, attempts in (("fgm", "fga"), ("fg3m", "fg3a"), ("ftm", "fta")):
            values.append(statistics[makes] / max(1., statistics[attempts]))
    return values


def _rotate_game(observation, stint_matrices):
    players = observation.player_id.to_numpy(dtype=np.int64)
    seconds = observation.minutes_seconds.to_numpy(dtype=float)
    shares = seconds / seconds.sum()
    key = str(observation.game_id.iat[0]), int(observation.team_id.iat[0])
    if key in stint_matrices:
        pair_players, pair_seconds = stint_matrices[key]
    else:
        pair_players = players
        participation = shares * 5
        pair_seconds = GAME_SECONDS * np.outer(participation, participation)
    return Rotation(players, shares, pair_players, pair_seconds)


def build_pregame_projection(games, boxscores, stints, *, recent_games=5, roster_size=12, min_prior_games=3):
    """Build same-season pregame inputs in the supplied game order.

    Positive-minute box scores update season-to-date player profiles and recent
    team rotations only after their calendar date. The cross-team overlap prior
    approximates shared seconds from independently projected participation.
    """
    if not (roster_size >= 5 and 1 <= min_prior_games <= recent_games):
        raise ValueError("Require at least five roster slots and a valid recent-game window")
    if games.game_id.duplicated().any():
        raise ValueError("Pregame targets must have unique game IDs")
    rich_columns = tuple(TRADITIONAL_STAT_COLUMNS.values())
    count_columns = ("pts", *rich_columns) if all(column in boxscores for column in rich_columns) else ("pts",)
    feature_names = tuple(f"{column}_per36_before_game" for column in count_columns)
    feature_names += ("minutes_per_prior_appearance", "prior_start_fraction", "log1p_prior_appearances")
    if "fga" in count_columns:
        feature_names += ("prior_fg_pct", "prior_fg3_pct", "prior_ft_pct")

    n = len(games)
    features = np.zeros((2, n, roster_size, len(feature_names)), dtype=np.float32)
    weights = np.zeros((2, n, roster_size), dtype=np.float32)
    overlaps = np.zeros((2, n, roster_size, roster_size), dtype=np.float32)
    cross = np.zeros((n, roster_size, roster_size), dtype=np.float32)
    player_ids = np.zeros((2, n, roster_size), dtype=np.int64)
    eligible = np.zeros(n, dtype=bool)

    stint_matrices = _stint_matrices(stints)
    columns = ["game_date", "season", *PLAYER_GAME_KEYS, "minutes_seconds", "is_starter", *count_columns]
    played = boxscores.loc[boxscores.minutes_seconds.gt(0), columns].copy()
    played["game_date"] = pd.to_datetime(played.game_date, errors="raise").dt.normalize()
    played = played.sort_values(["game_date", "game_id", "team_id", "player_id"])
    if (played.game_date.isna().any() or played.duplicated(PLAYER_GAME_KEYS).any()
            or not np.isfinite(played[["minutes_seconds", *count_columns]].to_numpy(dtype=float)).all()):
        raise ValueError("Invalid dated player box scores")
    observations = iter(played.groupby(["game_date", "game_id", "team_id"], sort=False))
    pending = next(observations, None)
    recent = defaultdict(lambda: deque(maxlen=recent_games))
    cumulative = {}
    latest_team = {}
    targets = games[["game_date", "season", "home_team_id", "away_team_id"]].reset_index(drop=True)
    targets["game_date"] = pd.to_datetime(targets.game_date, errors="raise").dt.normalize()
    if targets.game_date.isna().any():
        raise ValueError("Pregame targets require a valid calendar date")

    for game in targets.sort_values("game_date", kind="stable").itertuples():
        while pending is not None and pending[0][0] < game.game_date:
            (_, _, team), observation = pending
            season = observation.season.iat[0]
            rotation = _rotate_game(observation, stint_matrices)
            if len(rotation.players) >= 5:
                recent[season, team].append(rotation)
            quantities = observation[["minutes_seconds", "is_starter", *count_columns]].to_numpy(dtype=float)
            quantities[:, 0] /= 60
            for player, observed in zip(rotation.players, quantities):
                key = season, player
                latest_team[key] = team
                if key not in cumulative:
                    cumulative[key] = np.zeros(1 + len(observed))
                cumulative[key][0] += 1
                cumulative[key][1:] += observed
            pending = next(observations, None)

        teams = game.home_team_id, game.away_team_id
        previous = [recent[game.season, team] for team in teams]
        if any(len(rotation) < min_prior_games for rotation in previous):
            continue
        sides = [_team_projection(rotation, latest_team, game.season, team, roster_size)
                 for rotation, team in zip(previous, teams)]
        if any(side is None for side in sides):
            continue
        row = game.Index
        for side, (players, shares, overlap) in enumerate(sides):
            slots = slice(0, len(players))
            player_ids[side, row, slots] = players
            weights[side, row, slots] = shares
            overlaps[side, row, slots, slots] = overlap
            features[side, row, slots] = [_profile(cumulative[game.season, player], count_columns)
                                          for player in players]
        cross[row] = GAME_SECONDS * 25 * np.outer(weights[0, row], weights[1, row])
        eligible[row] = True

    return PregameProjection(*features, *weights, *overlaps, cross, *player_ids, eligible, feature_names)
