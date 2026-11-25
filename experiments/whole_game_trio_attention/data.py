"""Aggregate observed teammate-trio seconds in frozen whole-game roster order."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from whole_game.data_engineering.coplay import PLAYER_COLUMNS


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STINT_DATA_DIR = ROOT / "project/data/raw_6seasons/stints"
DEFAULT_ROSTER_AUDIT = ROOT / "experiments/whole_game_shuffled/data_6seasons/seed_42/player_minutes_audit.parquet"
SIDES = ("home", "away")
IDENTITY = ("game_id", "season", "season_type", "home_team_id", "away_team_id")
SOURCE_INDEX = "source_cohort_index"
TRIO_COLUMNS = np.array(list(combinations(range(5), 3)), dtype=np.int64)
STINT_COLUMNS = [*IDENTITY, "start_tenths", "end_tenths", "duration_seconds",
                 *PLAYER_COLUMNS["home"], *PLAYER_COLUMNS["away"]]


@dataclass(frozen=True)
class TeamTrios:
    slots: np.ndarray
    ticks: np.ndarray
    offsets: np.ndarray
    pair_seconds: np.ndarray


@dataclass(frozen=True)
class TrioLookup:
    games: pd.DataFrame
    game_ticks: np.ndarray
    minute_shares: np.ndarray
    side_tables: tuple[TeamTrios, TeamTrios]


def _read_stints(directory):
    if directory.is_file():
        paths = [directory]
    elif (directory / "nba_5v5_stints.parquet").is_file():
        paths = [directory / "nba_5v5_stints.parquet"]
    else:
        paths = [directory / f"{split}_audit.parquet" for split in ("train", "dev", "test")]
    # Whole-game labels, stint scores and other targets play no role in trios.
    return pd.concat([pd.read_parquet(path, columns=STINT_COLUMNS) for path in paths], ignore_index=True)


def _read_rosters(roster_audit):
    columns = [SOURCE_INDEX, "game_id", "season", "season_type", "side", "slot", "player_id",
               "team_id", "minutes", "minute_share"]
    slots = pd.read_parquet(roster_audit, columns=columns)
    slots["game_id"] = slots.game_id.astype(str)
    slots["team_id"] = slots.team_id.astype(str)
    if (slots[columns].isna().any().any() or not slots.side.isin(SIDES).all()
            or slots.duplicated(["game_id", "side", "slot"]).any()
            or slots.duplicated(["game_id", "player_id"]).any()):
        raise ValueError("Require unique, complete whole-game roster slots and player identities")
    games = slots[[SOURCE_INDEX, "game_id", "season", "season_type"]].drop_duplicates().sort_values(SOURCE_INDEX)
    games = games.reset_index(drop=True)
    if games.game_id.duplicated().any() or not np.array_equal(games[SOURCE_INDEX], np.arange(len(games))):
        raise ValueError("Canonical roster audit must cover each source game exactly once")
    if not np.array_equal(slots.sort_values([SOURCE_INDEX, "side", "slot"]).groupby(
        [SOURCE_INDEX, "side"], sort=False
    ).cumcount().sort_index(), slots.slot):
        raise ValueError("Roster slot indexes must be contiguous from zero within each side")

    roster_width = int(slots.slot.max()) + 1
    minute_shares = np.zeros((len(games), len(SIDES), roster_width), dtype=np.float32)
    official_seconds = np.zeros_like(minute_shares, dtype=np.float64)
    for side_index, side in enumerate(SIDES):
        players = slots.loc[slots.side.eq(side)]
        teams = players[[SOURCE_INDEX, "team_id"]].drop_duplicates().sort_values(SOURCE_INDEX)
        if not np.array_equal(teams[SOURCE_INDEX], games[SOURCE_INDEX]):
            raise ValueError(f"Require exactly one {side} team per source game")
        games[f"{side}_team_id"] = teams.team_id.to_numpy()
        positions = players[SOURCE_INDEX].to_numpy(), side_index, players.slot.to_numpy()
        minute_shares[positions] = players.minute_share.to_numpy(np.float32)
        official_seconds[positions] = players.minutes.to_numpy(np.float64) * 60
    if (not np.isfinite(official_seconds).all() or np.any(minute_shares < 0)
            or np.any(official_seconds < 0) or np.any((minute_shares > 0) != (official_seconds > 0))
            or np.any((minute_shares > 0).sum(axis=-1) < 5)
            or not np.allclose(minute_shares.sum(axis=-1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Roster audit must provide valid active player minutes and minute shares")
    return slots, games, minute_shares, official_seconds


def _align_stints(stints, games):
    game_positions = pd.Index(games.game_id).get_indexer(stints.game_id.astype(str))
    present = game_positions >= 0
    stints, game_positions = stints.loc[present], game_positions[present]
    starts, ends = stints.start_tenths.to_numpy(), stints.end_tenths.to_numpy()
    order = np.lexsort((starts, game_positions))
    stints, game_positions = stints.iloc[order], game_positions[order]
    starts, ends = starts[order], ends[order]
    if (not np.isfinite(starts).all() or not np.isfinite(ends).all()
            or not np.array_equal(starts, np.floor(starts)) or not np.array_equal(ends, np.floor(ends))):
        raise ValueError("Stints require finite integer clock tenths")
    delta = (ends - starts).astype(np.int64)
    starts_game = np.r_[True, game_positions[1:] != game_positions[:-1]]
    ends_game = np.r_[starts_game[1:], True]
    if (not np.array_equal(game_positions[starts_game], np.arange(len(games)))
            or not np.array_equal(starts, np.where(starts_game, 0, np.r_[0, ends[:-1]]))
            or np.any(delta <= 0)
            or not np.allclose(stints.duration_seconds.to_numpy(), delta / 10, atol=1e-7, rtol=0)):
        raise ValueError("Exact positive-duration stints must cover every retained game's clock once")
    for name in IDENTITY:
        if not np.array_equal(stints[name].astype(str), games[name].to_numpy()[game_positions]):
            raise ValueError(f"Stint and frozen roster identities disagree on {name}")
    return stints, game_positions, delta, ends[ends_game].astype(np.int64)


def _team_trios(stints, game_positions, delta, game_ticks, slots, official_seconds, side):
    game_count, roster_width = official_seconds.shape
    slot_index = pd.MultiIndex.from_frame(slots[[SOURCE_INDEX, "player_id"]])
    lineups = stints[PLAYER_COLUMNS[side]].to_numpy()
    aligned_index = slot_index.get_indexer(pd.MultiIndex.from_arrays([
        np.repeat(game_positions, lineups.shape[1]), lineups.ravel(),
    ]))
    if np.any(aligned_index < 0) or not slots.side.iloc[aligned_index].eq(side).all():
        raise ValueError(f"A {side} stint player is absent from the aligned whole-game roster")
    lineup_slots = np.sort(slots.slot.to_numpy()[aligned_index].reshape(-1, 5), axis=1)
    if np.any(np.diff(lineup_slots, axis=1) == 0):
        raise ValueError(f"A {side} stint has duplicate lineup slots")

    triples = lineup_slots[:, TRIO_COLUMNS]
    first, middle, last = triples.transpose(2, 0, 1)
    game_base = roster_width**3
    codes = game_positions[:, None] * game_base + (first * roster_width + middle) * roster_width + last
    keys, index = np.unique(codes.ravel(), return_inverse=True)
    ticks = np.bincount(index, weights=np.repeat(delta, len(TRIO_COLUMNS))).astype(np.int64)
    game, encoded = np.divmod(keys, game_base)
    first_two, last = np.divmod(encoded, roster_width)
    first, middle = np.divmod(first_two, roster_width)
    offsets = np.searchsorted(game, np.arange(game_count + 1))
    if (not np.array_equal(np.add.reduceat(ticks, offsets[:-1]), len(TRIO_COLUMNS) * game_ticks)
            or np.any(ticks <= 0)):
        raise ValueError(f"{side} trio exposure must sum to ten times the duration of each full game")

    # Each co-playing pair occurs in exactly three of the ten triples. Each
    # active player occurs in six triples. Reconstruct both from raw ticks.
    pair_ticks = np.zeros((game_count, roster_width, roster_width), dtype=np.int64)
    for left, right in ((first, middle), (first, last), (middle, last)):
        np.add.at(pair_ticks, (game, left, right), ticks)
        np.add.at(pair_ticks, (game, right, left), ticks)
    diagonal = np.arange(roster_width)
    player_ticks = pair_ticks.sum(axis=-1)
    if np.any(player_ticks % 12) or np.any(pair_ticks % 3):
        raise ValueError(f"{side} trio incidence does not yield integer player or pair clock ticks")
    player_seconds = player_ticks / 120.0
    if np.any(np.abs(player_seconds - official_seconds) > 0.6000001):
        raise ValueError(f"{side} trio player exposure disagrees with the official minutes audit")
    pair_ticks[:, diagonal, diagonal] = player_ticks // 4
    return TeamTrios(np.column_stack((first, middle, last)), ticks, offsets, (pair_ticks / 30).astype(np.float32))


def read_trio_lookup(stint_data_dir=DEFAULT_STINT_DATA_DIR, *, roster_audit=DEFAULT_ROSTER_AUDIT):
    """Build the reusable sparse table from raw or chronological audit clock data."""
    slots, games, shares, official_seconds = _read_rosters(Path(roster_audit))
    stints, game_positions, delta, game_ticks = _align_stints(_read_stints(Path(stint_data_dir)), games)
    tables = tuple(_team_trios(stints, game_positions, delta, game_ticks, slots, official_seconds[:, i], side)
                   for i, side in enumerate(SIDES))
    return TrioLookup(games, game_ticks, shares, tables)


def load_trio_arrays(game_data, trio_lookup):
    """Return ordered-game arrays of trio slots and seconds, padded with -1/0."""
    source = np.asarray(game_data.source_indices)
    if (source.ndim != 1 or source.dtype.kind not in "iu" or len(source) != len(game_data.audit)
            or len(source) == 0 or np.any(source < 0) or np.any(source >= len(trio_lookup.games))
            or len(np.unique(source)) != len(source)):
        raise ValueError("Whole-game partition has invalid canonical source indices")
    expected = trio_lookup.games.iloc[source]
    if (not np.array_equal(game_data.audit[SOURCE_INDEX], source)
            or not np.array_equal(game_data.audit.array_index, np.arange(len(source)))
            or any(not np.array_equal(game_data.audit[name].astype(str), expected[name]) for name in IDENTITY)
            or not np.allclose(game_data.audit.game_minutes.to_numpy() * 600, trio_lookup.game_ticks[source],
                               atol=1e-7, rtol=0)):
        raise ValueError("Trio source game identities or measured game durations disagree with prepared games")

    lengths = np.stack([np.diff(table.offsets)[source] for table in trio_lookup.side_tables], axis=1)
    shape = (len(source), len(SIDES), int(lengths.max()))
    indices = np.full((*shape, 3), -1, dtype=np.int64)
    seconds = np.zeros(shape, dtype=np.float32)
    for side_index, (side, table) in enumerate(zip(SIDES, trio_lookup.side_tables)):
        if (not np.array_equal(getattr(game_data, f"{side}_weights"), trio_lookup.minute_shares[source, side_index])
                or not np.array_equal(getattr(game_data, f"{side}_coplay"), table.pair_seconds[source])):
            raise ValueError(f"{side} frozen minute shares or pair exposures differ from the aligned trio source")
        for row, game in enumerate(source):
            positions = slice(table.offsets[game], table.offsets[game + 1])
            count = lengths[row, side_index]
            indices[row, side_index, :count] = table.slots[positions]
            seconds[row, side_index, :count] = table.ticks[positions] / 10
    return indices, seconds
