"""Load compact window indices; gather player features only for each batch."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "seed_42"


@dataclass(frozen=True)
class WindowSplit:
    profiles: np.ndarray
    home_indices: np.ndarray
    away_indices: np.ndarray
    context: np.ndarray
    margin: np.ndarray
    game_ids: np.ndarray
    start_tenths: np.ndarray
    end_tenths: np.ndarray
    name: str

    def __len__(self):
        return len(self.margin)

    def features(self, index):
        return {"home": self.profiles[self.home_indices[index]],
                "away": self.profiles[self.away_indices[index]],
                "context": self.context[index]}

    def limited(self, limit):
        from dataclasses import replace
        if limit is None:
            return self
        if limit < 1:
            raise ValueError("Limit must be positive")
        return replace(self, **{key: getattr(self, key)[:limit] for key in (
            "home_indices", "away_indices", "context", "margin", "game_ids", "start_tenths", "end_tenths")})


def load_split(directory, name, *, profiles=None, limit=None):
    if name not in {"train", "dev", "test"}:
        raise ValueError("Unknown split")
    directory = Path(directory)
    if profiles is None:
        profiles = np.load(directory / "profiles.npy", allow_pickle=False)
    if profiles.ndim != 2 or profiles.dtype != np.float32 or not np.isfinite(profiles).all():
        raise ValueError("Expected a finite float32 player-profile table")
    manifest = json.loads((directory / "feature_manifest.json").read_text())
    if len(manifest["feature_names"]) != profiles.shape[1]:
        raise ValueError("Profile columns disagree with the manifest")
    keys = ("home_indices", "away_indices", "context", "margin", "game_ids", "start_tenths", "end_tenths")
    with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
        if not set(keys) <= set(archive.files):
            raise ValueError("Window archive is missing required arrays")
        values = {key: archive[key] for key in keys}
    n = len(values["margin"])
    if not n or any(len(value) != n for value in values.values()):
        raise ValueError("Window arrays must be nonempty and aligned")
    for key in ("home_indices", "away_indices"):
        index = values[key]
        if (index.shape != (n, 5) or index.dtype.kind not in "iu" or
                np.any(index < 0) or np.any(index >= len(profiles))):
            raise ValueError("Expected five valid profile indices per lineup")
    lineup = np.concatenate([values["home_indices"], values["away_indices"]], axis=1)
    if np.any(np.diff(np.sort(lineup, axis=1), axis=1) == 0):
        raise ValueError("A player cannot appear twice in the starting lineups")
    for key, shape in (("context", (n, 2)), ("margin", (n,))):
        value = values[key]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid finite float32 {key}")
    start, end = values["start_tenths"], values["end_tenths"]
    if (start.dtype.kind not in "iu" or end.dtype.kind not in "iu" or
            np.any(end - start != 3000) or np.any(start % 600) or
            np.any(start < 0) or np.any(end > 28800)):
        raise ValueError("Require five-minute regulation windows on a one-minute grid")
    if not np.allclose(values["context"][:, 1], start / 28800, rtol=0, atol=1e-7):
        raise ValueError("Elapsed-time context does not match window starts")
    ids = values["game_ids"]
    if ids.ndim != 1 or ids.dtype.kind not in "US" or np.any(ids == ""):
        raise ValueError("Require one game ID per window")
    identity = np.rec.fromarrays([ids, start], names="game,start")
    if len(np.unique(identity)) != n:
        raise ValueError("Duplicate game/window")
    return WindowSplit(profiles=profiles, name=name, **values).limited(limit)


def check_split_separation(*splits):
    for i, first in enumerate(splits):
        for second in splits[i + 1:]:
            if set(first.game_ids) & set(second.game_ids):
                raise ValueError(f"Games overlap between {first.name} and {second.name}")
