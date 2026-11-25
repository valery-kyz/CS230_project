"""Gather actual five-player matchups and their durations for each window."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data/seed_42"


@dataclass(frozen=True)
class WindowSplit:
    profiles: np.ndarray
    segment_home: np.ndarray
    segment_away: np.ndarray
    segment_indices: np.ndarray
    duration_weights: np.ndarray
    context: np.ndarray
    margin: np.ndarray
    game_ids: np.ndarray
    start_tenths: np.ndarray
    end_tenths: np.ndarray
    name: str

    def __len__(self):
        return len(self.margin)

    def features(self, index):
        weights = self.duration_weights[index]
        indices = self.segment_indices[index]
        if weights.ndim != 2:
            raise ValueError("Select a batch of windows, not a scalar row")
        width = int((weights > 0).sum(axis=1).max())
        weights, indices = weights[:, :width], indices[:, :width]
        active = weights[:, :, None, None] > 0
        return dict(home=np.where(active, self.profiles[self.segment_home[indices]], 0.),
                    away=np.where(active, self.profiles[self.segment_away[indices]], 0.),
                    duration_weights=weights, context=self.context[index])

    def limited(self, limit):
        if limit is None:
            return self
        if limit < 1:
            raise ValueError("Limit must be positive")
        return replace(self, **{key: getattr(self, key)[:limit] for key in (
            "segment_indices", "duration_weights", "context", "margin", "game_ids", "start_tenths", "end_tenths")})


def load_split(directory, name, *, profiles=None, limit=None):
    directory = Path(directory)
    if name not in {"train", "dev", "test"}:
        raise ValueError("Unknown split")
    if profiles is None:
        profiles = np.load(directory / "profiles.npy", allow_pickle=False)
    manifest = json.loads((directory / "feature_manifest.json").read_text())
    if (profiles.ndim != 2 or profiles.dtype != np.float32 or not np.isfinite(profiles).all()
            or profiles.shape[1] != len(manifest["feature_names"])):
        raise ValueError("Invalid profile table or feature order")
    with np.load(directory / "segments.npz", allow_pickle=False) as archive:
        home, away = archive["home_indices"], archive["away_indices"]
        segment_games = archive["game_ids"]
        segment_start, segment_end = archive["start_tenths"], archive["end_tenths"]
    for lineup in (home, away):
        if (lineup.ndim != 2 or lineup.shape[1] != 5 or lineup.dtype.kind not in "iu"
                or np.any(lineup < 0) or np.any(lineup >= len(profiles))):
            raise ValueError("Segments must contain five valid profile indices per team")
    if home.shape != away.shape or len(home) != len(segment_games):
        raise ValueError("Misaligned segment table")
    if np.any(np.diff(np.sort(np.concatenate([home, away], axis=1), axis=1), axis=1) == 0):
        raise ValueError("Duplicate player within a segment")
    keys = ("segment_indices", "duration_weights", "context", "margin", "game_ids", "start_tenths", "end_tenths")
    with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
        values = {key: archive[key] for key in keys}
    n = len(values["margin"])
    if not n or any(len(value) != n for value in values.values()):
        raise ValueError("Window arrays must be nonempty and aligned")
    indices, weights = values["segment_indices"], values["duration_weights"]
    if (indices.ndim != 2 or indices.shape != weights.shape or indices.dtype.kind not in "iu"
            or weights.dtype != np.float32 or not np.isfinite(weights).all() or np.any(weights < 0)
            or np.any(indices < 0) or np.any(indices >= len(home))
            or not np.allclose(weights.sum(axis=1), 1., atol=1e-6, rtol=0)):
        raise ValueError("Require valid segment indices and positive duration shares summing to one")
    if np.any(np.diff((weights > 0).astype(int), axis=1) > 0):
        raise ValueError("Padding must follow real segments")
    start, end, games = values["start_tenths"], values["end_tenths"], values["game_ids"]
    if (start.shape != (n,) or end.shape != (n,) or np.any(end-start != 3000)
            or np.any(start % 600) or np.any(start < 0) or np.any(end > 28800)):
        raise ValueError("Require five-minute regulation windows on a one-minute grid")
    active = weights > 0
    if np.any(segment_games[indices][active] != np.broadcast_to(games[:, None], indices.shape)[active]):
        raise ValueError("A window contains another game's segment")
    overlap = np.maximum(0, np.minimum(segment_end[indices], end[:, None])
                         - np.maximum(segment_start[indices], start[:, None]))
    if not np.allclose(weights[active], (overlap/3000.)[active], atol=1e-7, rtol=0):
        raise ValueError("Duration shares do not match actual segment overlap")
    for key, shape in (("context", (n, 2)), ("margin", (n,))):
        if (values[key].shape != shape or values[key].dtype != np.float32
                or not np.isfinite(values[key]).all()):
            raise ValueError(f"Invalid {key}")
    if not np.allclose(values["context"][:, 1], start/28800., atol=1e-7, rtol=0):
        raise ValueError("Context must use the window's starting clock")
    if len(np.unique(np.rec.fromarrays([games, start], names="game,start"))) != n:
        raise ValueError("Duplicate game/window")
    return WindowSplit(profiles, home, away, name=name, **values).limited(limit)


def check_split_separation(*splits):
    for i, first in enumerate(splits):
        for second in splits[i+1:]:
            if set(first.game_ids) & set(second.game_ids):
                raise ValueError(f"Games overlap between {first.name} and {second.name}")
