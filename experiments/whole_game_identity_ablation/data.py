"""Align train-only identity vocabularies to the prepared co-play arrays."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from experiments.whole_game_training_seasons.prepare import DEFAULT_SOURCE
from model.common import file_hash


DEFAULT_ROSTER = DEFAULT_SOURCE / "player_minutes_audit.parquet"
SIDES = ("home", "away")
TEAM_COLUMNS = [f"{side}_team_id" for side in SIDES]
GAME_COLUMNS = ["game_id", "season", "season_type", "source_cohort_index"]


class IdentityArrays(NamedTuple):
    home_player: np.ndarray
    away_player: np.ndarray
    team: np.ndarray
    team_season: np.ndarray


@dataclass(frozen=True)
class IdentityVocab:
    player: dict[int, int]
    team: dict[int, int]
    team_season: dict[str, int]

    @property
    def sizes(self):
        return len(self.player) + 1, len(self.team) + 1, len(self.team_season) + 1

    def to_dict(self):
        return {
            "player": {str(key): value for key, value in self.player.items()},
            "team": {str(key): value for key, value in self.team.items()},
            "team_season": dict(self.team_season),
        }

    @classmethod
    def from_dict(cls, values):
        return cls({int(key): value for key, value in values["player"].items()},
                   {int(key): value for key, value in values["team"].items()},
                   dict(values["team_season"]))


def _roster_players(data, roster_path):
    columns = [*GAME_COLUMNS, "side", "slot", "player_id", "team_id", "minute_share"]
    slots = pd.read_parquet(roster_path, columns=columns)
    positions = slots.merge(data.audit[[*GAME_COLUMNS, "array_index", *TEAM_COLUMNS]],
                            on="source_cohort_index", validate="many_to_one",
                            suffixes=("_roster", "_model"))
    for field in ("game_id", "season", "season_type"):
        if not positions[f"{field}_roster"].eq(positions[f"{field}_model"]).all():
            raise ValueError(f"The source roster and prepared game audits disagree on {field}")
    if (set(positions.side) != set(SIDES)
            or positions.duplicated(["array_index", "side", "slot"]).any()
            or positions.duplicated(["array_index", "player_id"]).any()
            or not pd.api.types.is_integer_dtype(positions.player_id)
            or not positions.player_id.gt(0).all()
            or not pd.api.types.is_integer_dtype(positions.slot)):
        raise ValueError("The source roster contains invalid player identities or slots")

    result = []
    for side in SIDES:
        active = positions.loc[positions.side.eq(side)]
        weights = getattr(data, f"{side}_weights")
        rows = active.array_index.to_numpy(dtype=np.int64)
        player_slots = active.slot.to_numpy(dtype=np.int64)
        if not np.all((0 <= rows) & (rows < len(data))) or not np.all(
            (0 <= player_slots) & (player_slots < weights.shape[1])
        ):
            raise ValueError(f"Invalid {side} player coordinates in roster audit")
        if (not active.team_id.astype(str).eq(active[f"{side}_team_id"].astype(str)).all()
                or not np.array_equal(weights[rows, player_slots], active.minute_share.to_numpy(np.float32))):
            raise ValueError(f"Team IDs or minute shares disagree for the {side} roster")
        players = np.zeros(weights.shape, dtype=np.int64)
        players[rows, player_slots] = active.player_id.to_numpy(np.int64)
        if not np.array_equal(players > 0, weights > 0):
            raise ValueError(f"The {side} roster identities disagree with the active minute mask")
        result.append(players)
    return tuple(result)


def _encode(values, mapping):
    unique, inverse = np.unique(values, return_inverse=True)
    codes = np.fromiter((mapping.get(key, 0) for key in unique), dtype=np.int64, count=len(unique))
    return codes[inverse.ravel()].reshape(values.shape)


def load_identities(data_dir, split_name, data, vocab=None, *, roster_path=DEFAULT_ROSTER):
    """Use the common audited cohort for roster order, fitting IDs on training games only."""
    if split_name not in {"train", "dev", "test"} or not data.audit.split.eq(split_name).all():
        raise ValueError("Identity split must match the prepared data partition")
    if split_name != "train" and vocab is None:
        raise ValueError("Pass the fitted training vocabulary for validation and test")
    data_dir, roster_path = Path(data_dir).resolve(), Path(roster_path)
    # Historical and shuffled partitions keep the original cohort index and roster slot order.
    manifest_paths = (data_dir / "split_manifest.json", data_dir.parents[1] / "summary.json")
    for manifest_path in manifest_paths:
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            expected = manifest.get("source_sha256", {}).get(DEFAULT_ROSTER.name)
            if expected is not None and file_hash(roster_path) != expected:
                raise ValueError("The source roster differs from the frozen cohort audit")
            break

    home, away = _roster_players(data, roster_path)
    teams = data.audit[TEAM_COLUMNS].to_numpy(np.int64)
    if np.any(teams <= 0) or np.any(teams[:, 0] == teams[:, 1]) or data.audit.season.isna().any():
        raise ValueError("Require distinct NBA team IDs and a season for each game")
    seasons = data.audit.season.to_numpy(dtype=str)
    team_seasons = np.array([[f"{season}|{team}" for team in row] for season, row in zip(seasons, teams)])
    if vocab is None:
        players = np.unique(np.stack((home, away)))
        vocab = IdentityVocab(
            {int(key): i for i, key in enumerate(players[players > 0], start=1)},
            {int(key): i for i, key in enumerate(np.unique(teams), start=1)},
            {str(key): i for i, key in enumerate(np.unique(team_seasons), start=1)},
        )
    return IdentityArrays(_encode(home, vocab.player), _encode(away, vocab.player),
                          _encode(teams, vocab.team), _encode(team_seasons, vocab.team_season)), vocab
