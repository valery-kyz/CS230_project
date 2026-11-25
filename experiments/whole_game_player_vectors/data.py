"""Adapt frozen, game-shuffled whole-game tensors to player-ID/count supervision."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_shared_mlp.data import validate_vocabulary


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "experiments/whole_game_shuffled/data_6seasons/seed_42"
IDENTITY_COLUMNS = ["game_id", "array_index", "split", "source_cohort_index"]


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class GameSplit:
    features: dict
    target: np.ndarray
    game_ids: np.ndarray
    stint_ids: np.ndarray
    split: str
    unseen: np.ndarray

    def __len__(self):
        return len(self.target)


def assignments(directory, manifest):
    counts = manifest["split_game_counts"]
    require(set(counts) == {"train", "dev", "test"} and all(
        isinstance(counts[name], int) and counts[name] > 0 for name in counts), "Invalid game split counts")
    total = sum(counts.values())
    order = np.random.default_rng(manifest["seed"]).permutation(total)
    audits, seen, start = {}, set(), 0
    for name in ("train", "dev", "test"):
        frame = pd.read_parquet(Path(directory)/f"{name}_audit.parquet", columns=IDENTITY_COLUMNS)
        ids = frame.game_id.astype(str)
        require(len(frame) == counts[name] and np.array_equal(frame.array_index, np.arange(len(frame)))
            and frame["split"].eq(name).all() and not ids.duplicated().any() and not frame.game_id.isna().any()
            and ids.str.strip().ne("").all(), "Game identity audits are invalid")
        require(not (seen & set(ids)), "A whole game crosses partitions")
        require(np.array_equal(frame.source_cohort_index.to_numpy(), order[start:start+len(frame)]),
                "Game assignments differ from the frozen shuffled permutation")
        seen.update(ids)
        audits[name] = frame
        start += len(frame)
    return audits


def vocabulary(directory):
    slots = pd.read_parquet(Path(directory)/"player_minutes_audit.parquet",
                           columns=["player_id"], filters=[("split", "=", "train")])
    values = pd.to_numeric(slots.player_id, errors="raise").to_numpy(np.float64)
    require(len(values) > 0 and np.isfinite(values).all() and np.all(values > 0)
            and np.all(values == np.floor(values)) and np.all(values < 2**53), "Invalid training NBA IDs")
    return validate_vocabulary({str(int(player)): i for i, player in enumerate(np.unique(values), start=1)})


def load_split(directory, split, mapping, identity_audit):
    directory = Path(directory)
    mapping = validate_vocabulary(mapping)
    config = read(directory/"config.json")
    for filename in (f"{split}.npz", f"{split}_audit.parquet"):
        require(file_hash(directory/filename) == config["output_sha256"][filename],
                f"Prepared input changed: {filename}")
    with np.load(directory/f"{split}.npz", allow_pickle=False) as archive:
        names = ("home", "away", "home_weights", "away_weights", "score")
        require(set(names) <= set(archive.files), "Missing whole-game arrays")
        arrays = {name: archive[name] for name in names}
    audit = pd.read_parquet(directory/f"{split}_audit.parquet")
    require(audit[IDENTITY_COLUMNS].equals(identity_audit), "Game order changed after identity audit")
    n = len(audit)
    home, away = arrays["home"], arrays["away"]
    require(home.ndim == 3 and home.shape == away.shape and home.shape[0] == n and home.shape[2] == 507,
            "Require aligned 507-feature player tensors")
    require(all(value.dtype == np.float32 and np.isfinite(value).all() for value in arrays.values()),
            "Prepared arrays must be finite float32")
    points = audit[["home_points", "away_points"]].to_numpy(np.float64)
    minutes = audit.game_minutes.to_numpy(np.float64)
    overtime = audit.overtime_periods.to_numpy(np.float64)
    require(np.isfinite(points).all() and np.all(points >= 0) and np.all(points == np.floor(points))
            and np.all(points[:, 0] != points[:, 1]), "Final games need valid, decisive integer point totals")
    require(np.array_equal(points, audit[["pbp_final_home", "pbp_final_away"]].to_numpy(np.float64))
            and np.array_equal(arrays["score"], points[:, 0]-points[:, 1]), "Final point labels disagree")
    require(np.isfinite(minutes).all() and np.isfinite(overtime).all() and np.all(overtime >= 0)
            and np.all(overtime == np.floor(overtime)) and np.array_equal(minutes, 48.+5.*overtime),
            "Game duration must include the recorded overtime")
    slots = pd.read_parquet(directory/"player_minutes_audit.parquet", filters=[("split", "=", split)])
    require(set(slots.game_id.astype(str)) == set(audit.game_id.astype(str))
            and not slots.duplicated(["game_id", "player_id"]).any()
            and not slots.duplicated(["game_id", "side", "slot"]).any()
            and slots.side.isin(["home", "away"]).all(), "Roster identities must align without duplicate players")
    features = dict(minutes=minutes.astype(np.float32)[:, None])
    for side in ("home", "away"):
        weight = arrays[f"{side}_weights"]
        require(weight.shape == home.shape[:2] and np.all(weight >= 0)
            and np.allclose(weight.sum(1), 1., rtol=0, atol=1e-6)
            and np.all(arrays[side][weight == 0] == 0), "Invalid normalized minute weights or padding")
        roster = slots.loc[slots.side.eq(side)]
        row = roster.array_index.to_numpy(np.int64)
        slot = roster.slot.to_numpy(np.int64)
        require(np.all((row >= 0) & (row < n)) and np.all((slot >= 0) & (slot < home.shape[1])),
                "Roster row/slot is outside its tensor")
        require(np.array_equal(roster.game_id.astype(str).to_numpy(), audit.game_id.astype(str).to_numpy()[row])
                and np.array_equal(roster.team_id.astype(str).to_numpy(), audit[f"{side}_team_id"].astype(str).to_numpy()[row]),
                "Player NBA IDs or teams are misaligned with game rows")
        player_ids = roster.player_id.to_numpy(np.float64)
        require(np.isfinite(player_ids).all() and np.all(player_ids > 0)
            and np.all(player_ids == np.floor(player_ids)) and np.all(player_ids < 2**53), "Invalid player IDs")
        player_minutes = roster.minutes.to_numpy(np.float64)
        total = np.bincount(row, weights=player_minutes, minlength=n)
        require(np.isfinite(player_minutes).all() and np.all(player_minutes > 0)
                and np.all(player_minutes <= minutes[row]+.25)
                and np.all(np.abs(total-5.*minutes) <= .25), "Invalid individual/team game minutes")
        expected_weights = np.zeros_like(weight)
        expected_weights[row, slot] = (player_minutes/total[row]).astype(np.float32)
        require(np.allclose(weight, expected_weights, rtol=0, atol=1e-7)
                and np.allclose(weight[row, slot], roster.minute_share.to_numpy(), rtol=0, atol=1e-7),
                "Player minutes do not reproduce prepared minute weights")
        encoded = np.zeros(weight.shape, np.int32)
        encoded[row, slot] = np.array([mapping.get(str(int(player)), 0) for player in player_ids], np.int32)
        features.update({f"{side}_stats": arrays[side], f"{side}_ids": encoded, f"{side}_weights": weight})
    unseen = np.any((features["home_ids"] == 0) & (features["home_weights"] > 0), axis=1) | np.any(
        (features["away_ids"] == 0) & (features["away_weights"] > 0), axis=1)
    return GameSplit(features, points.astype(np.float32), audit.game_id.astype(str).to_numpy(),
                     np.full(n, "whole_game"), split, unseen)


def load_cache(directory=DEFAULT_DATA, *, training=True):
    directory = Path(directory).resolve()
    manifest, preprocessing, split_manifest = [read(directory/name) for name in (
        "feature_manifest.json", "preprocessing.json", "split_manifest.json")]
    names = manifest.get("feature_names", [])
    require(manifest.get("feature_count") == 507 and len(names) == len(set(names)) == 507
            and names == preprocessing.get("feature_names"), "Require the original aligned 507 features")
    require(split_manifest.get("protocol") == "random_game_permutation"
            and split_manifest.get("sample_unit") == "game", "Use shuffled whole games only")
    prepared = read(directory/"config.json")
    for filename in ("preprocessing.json", "training_profile_keys.json"):
        require(file_hash(directory/filename) == prepared["output_sha256"][filename],
                f"Prepared metadata changed: {filename}")
    audits = assignments(directory, split_manifest)
    mapping = vocabulary(directory)
    partitions = ("train", "dev") if training else ("test",)
    splits = {name: load_split(directory, name, mapping, audits[name]) for name in partitions}
    filenames = ["feature_manifest.json", "preprocessing.json", "split_manifest.json", "training_profile_keys.json",
                 "player_minutes_audit.parquet", *[f"{name}{suffix}" for name in partitions for suffix in (".npz", "_audit.parquet")]]
    hashes = {name: file_hash(directory/name) for name in filenames}
    return dict(directory=directory, splits=splits, vocabulary=mapping, manifest=manifest,
                split_manifest=split_manifest, hashes=hashes, max_players=splits[partitions[0]].features["home_ids"].shape[1])
