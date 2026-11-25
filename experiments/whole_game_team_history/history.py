"""Build separate, date-causal game histories for the home and away teams."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from whole_game.data_engineering.coplay import PLAYER_COLUMNS


SIDES = ("home", "away")
GAME_COLUMNS = ("game_id", "game_date", "season", "home_team_id", "away_team_id",
                "pbp_final_home", "pbp_final_away")
STINT_COLUMNS = ("game_id", "duration_seconds", "end_tenths",
                 *PLAYER_COLUMNS["home"], *PLAYER_COLUMNS["away"])
PAIR_COLUMNS = np.array(list(combinations(range(5), 2)))
FEATURE_NAMES = (
    "scored_points_per_court_minute",
    "allowed_points_per_court_minute",
    "played_at_home",
    "active_player_count",
    "top_five_players_minute_share",
    "most_used_lineup_time_share",
    "effective_lineup_count",
    "teammate_pair_time_concentration",
    "observed_rotation_fraction",
    "prior_game_minute_share_overlap",
    "days_since_prior_game",
    "has_prior_game",
    "days_before_target_game",
)


@dataclass(frozen=True)
class TeamHistory:
    values: np.ndarray
    mask: np.ndarray
    feature_names: tuple[str, ...]
    source_rows: np.ndarray


def _rotation(lineups, durations):
    """Summarize observed rotation use and key player minute shares by ID."""
    lineups = np.sort(lineups, axis=1)
    if np.any(lineups[:, 1:] == lineups[:, :-1]):
        raise ValueError("A five-player stint contains a repeated player")
    player_ids, player_index = np.unique(lineups, return_inverse=True)
    player_index = player_index.reshape(lineups.shape)
    _, lineup_index = np.unique(player_index, axis=0, return_inverse=True)
    player_time = np.bincount(player_index.ravel(), weights=np.repeat(durations, 5))
    player_shares = player_time / player_time.sum()
    lineup_time = np.bincount(lineup_index.ravel(), weights=durations)
    lineup_shares = lineup_time / lineup_time.sum()
    left, right = player_index[:, PAIR_COLUMNS].transpose(2, 0, 1)
    pair_codes = (left * len(player_ids) + right).ravel()
    pair_time = np.bincount(pair_codes, weights=np.repeat(durations, len(PAIR_COLUMNS)))
    pair_shares = pair_time / pair_time.sum()
    summary = (len(player_ids), np.sort(player_shares)[-5:].sum(), lineup_shares.max(),
               1.0 / np.square(lineup_shares).sum(), np.square(pair_shares).sum())
    return summary, dict(zip(player_ids, player_shares))


def _game_rotations(games, stints):
    game_index = pd.Index(games.game_id.astype(str))
    positions = game_index.get_indexer(stints.game_id.astype(str))
    order = np.argsort(positions, kind="stable")
    order = order[positions[order] >= 0]
    positions = positions[order]
    limits = np.searchsorted(positions, np.arange(len(games) + 1))
    if np.any(np.diff(limits) == 0):
        raise ValueError("Every game must have observed rotation stints")

    seconds = stints.duration_seconds.to_numpy(dtype=np.float64)[order]
    end_tenths = stints.end_tenths.to_numpy(dtype=np.float64)[order]
    if (not np.isfinite(seconds).all() or np.any(seconds <= 0)
            or not np.isfinite(end_tenths).all() or np.any(end_tenths <= 0)):
        raise ValueError("Rotation stints require positive clock values")
    observed_seconds = np.add.reduceat(seconds, limits[:-1])
    if "game_minutes" in games:
        game_minutes = games.game_minutes.to_numpy(dtype=np.float64)
    else:
        # A raw source game with incomplete stints still played at least 48 minutes.
        game_minutes = np.maximum(48., np.maximum.reduceat(end_tenths, limits[:-1]) / 600.)
    if (not np.isfinite(game_minutes).all() or np.any(game_minutes <= 0)
            or np.any(observed_seconds > game_minutes * 60 + 0.1)):
        raise ValueError("Observed rotation time exceeds the recorded game clock")

    summaries = np.empty((len(games), 2, 5), dtype=np.float32)
    distributions = []
    for side_index, side in enumerate(SIDES):
        lineups = stints.loc[:, PLAYER_COLUMNS[side]].to_numpy(dtype=np.float64)[order]
        if (not np.isfinite(lineups).all() or np.any(lineups <= 0)
                or not np.array_equal(lineups, np.floor(lineups))):
            raise ValueError("Rotation stints require positive integer player IDs")
        lineups = lineups.astype(np.int64)
        per_game = []
        for row, (start, stop) in enumerate(zip(limits[:-1], limits[1:])):
            selection = slice(start, stop)
            summary, player_shares = _rotation(lineups[selection], seconds[selection])
            summaries[row, side_index] = summary
            per_game.append(player_shares)
        distributions.append(per_game)
    return summaries, distributions, game_minutes, observed_seconds / (game_minutes * 60)


def build_team_history(games, stints, *, length=10):
    """Return histories in input game order, home first, oldest to newest.

    Valid rows are packed on the left. The remaining values and mask are zero
    and source row indices are -1. History restarts every NBA season. Each
    request uses only completed games from earlier calendar days, including
    when several input rows share a date.
    """
    if (not isinstance(length, int) or isinstance(length, bool) or length < 1
            or games.empty or set(GAME_COLUMNS) - set(games) or set(STINT_COLUMNS) - set(stints)):
        raise ValueError("Require audited game and rotation tables and a positive history length")
    if games.loc[:, list(GAME_COLUMNS)].isna().any().any() or games.game_id.astype(str).duplicated().any():
        raise ValueError("Require unique game IDs and complete game metadata")
    dates = pd.to_datetime(games.game_date).to_numpy(dtype="datetime64[D]").astype(np.int64)
    teams = games[["home_team_id", "away_team_id"]].to_numpy()
    if np.any(teams[:, 0] == teams[:, 1]):
        raise ValueError("A game must involve two different teams")
    seasons = games.season.to_numpy()
    scores = games[["pbp_final_home", "pbp_final_away"]].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Require finite nonnegative scoreboard points")
    rotations, distributions, minutes, observed_fraction = _game_rotations(games, stints)
    order = np.lexsort((games.game_id.astype(str).to_numpy(), dates))
    boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(dates[order])), len(order)]

    values = np.zeros((len(games), 2, length, len(FEATURE_NAMES)), dtype=np.float32)
    source_rows = np.full((len(games), 2, length), -1, dtype=np.int32)
    histories = defaultdict(lambda: deque(maxlen=length))
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        pending = []
        for row in order[start:stop]:
            for side_index in range(2):
                key = (seasons[row], teams[row, side_index])
                prior = histories[key]
                for position, (previous_row, previous_vector, _) in enumerate(prior):
                    values[row, side_index, position, :-1] = previous_vector
                    values[row, side_index, position, -1] = dates[row] - dates[previous_row]
                    source_rows[row, side_index, position] = previous_row

                shares = distributions[side_index][row]
                overlap, rest = 0., 0
                if prior:
                    previous_row, _, previous_shares = prior[-1]
                    overlap = sum(min(fraction, previous_shares.get(player, 0.))
                                  for player, fraction in shares.items())
                    rest = dates[row] - dates[previous_row]
                vector = (scores[row, side_index] / minutes[row],
                          scores[row, 1 - side_index] / minutes[row], side_index == 0,
                          *rotations[row, side_index], observed_fraction[row], overlap, rest, bool(prior))
                pending.append((key, row, vector, shares))
        # A completed record becomes available only after the entire day is read.
        for key, row, vector, shares in pending:
            histories[key].append((row, vector, shares))
    return TeamHistory(values, source_rows >= 0, FEATURE_NAMES, source_rows)
