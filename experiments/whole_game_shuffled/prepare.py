"""Refit whole-game preprocessing after random game-level reassignment.

The retained cohort, roster order, actual minutes and observed overlap are
unchanged. Previously normalized profile tensors are never used as raw data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from season_aggregates.data_engineering.prepare import clean_profiles
from whole_game.data_engineering.features import fit_preprocessor, transform
from whole_game.data_engineering.prepare import KEYS, FLAGS, _plan

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "whole_game/data_engineering/outputs/training_coplay/chronological"
DEFAULT_OUTPUT = ROOT / "experiments/whole_game_shuffled/data"
GENERATED_BY = "experiments.whole_game_shuffled.prepare"
SPLITS = ("train", "dev", "test")
UNCHANGED_KEYS = ("home_weights", "away_weights", "score", "home_coplay", "away_coplay", "cross_coplay")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shuffled_indices(n, seed, counts):
    """Exactly cover n distinct game indices, preserving prior split sizes."""
    if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed < 2**32):
        raise ValueError("Require uint32 split seed")
    if (set(counts) != set(SPLITS)
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0 for v in counts.values())
            or sum(counts.values()) != n):
        raise ValueError("Positive split counts must exactly cover all games")
    order = np.random.default_rng(seed).permutation(n)
    stop = np.cumsum([counts[s] for s in SPLITS])
    return dict(zip(SPLITS, np.split(order, stop[:-1])))


def clean_raw_profiles(slots, profiles, feature_plan):
    """Reproduce original quality cleaning from raw profile source values."""
    manifest, names, selected, candidates, metadata, denominator = _plan(profiles, feature_plan)
    keys = slots[KEYS].drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    schema = set(pq.read_schema(profiles).names)
    auxiliaries = set()
    for name in candidates:
        info = metadata.get(name, {})
        auxiliaries.update(c for c in (info.get("exposure_games_column"), info.get("exposure_minutes_column")) if c)
        if info.get("per_mode") == "Totals":
            for suffix, replacement in (("_FG3_PCT", "_FG3A"), ("_FG2_PCT", "_FG2A"),
                    ("_FG_PCT", "_FGA"), ("_FT_PCT", "_FTA"), ("_EFG_PCT", "_FGA")):
                if name.endswith(suffix):
                    auxiliaries.add(name[:-len(suffix)] + replacement)
                    break
    if not set(KEYS + candidates) <= schema:
        raise ValueError("Raw profiles lack requested feature columns")
    filters = [[("season", "=", str(season)), ("season_type", "=", str(phase)),
                ("player_id", "in", group.player_id.tolist())]
               for (season, phase), group in keys.groupby(["season", "season_type"], sort=True)]
    frame = pd.read_parquet(profiles, columns=list(dict.fromkeys(KEYS + candidates + sorted(auxiliaries & schema))), filters=filters)
    if frame.duplicated(KEYS).any():
        raise ValueError("Raw profiles must have unique season/phase/player keys")
    cleaned, quality = clean_profiles(frame, candidates, metadata, minimum_minutes=30.)
    statistical = [name for name in candidates if metadata.get(name, {}).get("kind") not in {"physical", "position", "exposure"}]
    observed = cleaned[statistical or candidates].notna().any(axis=1)
    available_phases = set(map(tuple, frame.loc[observed, ["season", "season_type"]].to_numpy()))
    needed_phases = set(map(tuple, keys[["season", "season_type"]].drop_duplicates().to_numpy()))
    if needed_phases - available_phases:
        raise ValueError("An entire required season/phase is unavailable")
    source_index = pd.MultiIndex.from_frame(frame[KEYS])
    requested = pd.MultiIndex.from_frame(keys[KEYS])
    matched = source_index.get_indexer(requested) >= 0
    values = cleaned.set_axis(source_index).reindex(requested)
    fraction = values.isna().sum(axis=1).to_numpy(float) / denominator
    values = values.reindex(columns=selected)
    values[FLAGS[0]] = matched.astype(float)
    values[FLAGS[1]] = fraction
    binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == FLAGS[0]]
    return keys, values[names].to_numpy(np.float32), names, binary, quality


def fit_training_profiles(raw, keys, training_keys, names, binary):
    """Fit only the unique profiles occurring in the newly assigned train games."""
    lookup = {tuple(row): i for i, row in enumerate(keys[KEYS].to_numpy())}
    positions = np.array(sorted(lookup[tuple(key)] for key in set(training_keys)), np.int64)
    if not len(positions):
        raise ValueError("Training must contain at least one player profile")
    state = fit_preprocessor(raw[positions], names, binary,
                             fixed_ranges={FLAGS[1]: 1.} if FLAGS[1] in names else {},
                             clip_percentiles=(.5, 99.5))
    records = keys.iloc[positions][KEYS].to_dict("records")
    state["training_profile_keys_sha256"] = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return state, transform(raw, state), records


def load_source(source_dir=DEFAULT_SOURCE):
    """Read immutable roster/overlap data plus freshly cleaned raw profiles."""
    source = Path(source_dir).resolve()
    preparation = _read(source / "source_preparation_config.json")
    profiles, feature_plan = Path(preparation["profiles"]), Path(preparation["feature_plan"])
    manifest = _read(source / "feature_manifest.json")
    if manifest.get("feature_count") != 507 or manifest.get("coplay_units") != "seconds":
        raise ValueError("Require the existing 507-feature observed-co-play cohort")
    audits, chunks, counts, files = [], {key: [] for key in UNCHANGED_KEYS}, {}, []
    offset = 0
    for split in SPLITS:
        audit = pd.read_parquet(source / f"{split}_audit.parquet").sort_values("array_index").reset_index(drop=True)
        if (audit.game_id.duplicated().any() or not audit["split"].eq(split).all()
                or not np.array_equal(audit.array_index, np.arange(len(audit)))):
            raise ValueError("Source game audits are not unique and aligned")
        audit["source_split"] = split
        audit["source_array_index"] = audit.array_index.to_numpy()
        audit["archive_index"] = np.arange(len(audit)) + offset
        with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
            if set(archive.files) != {"home", "away", *UNCHANGED_KEYS}:
                raise ValueError("Unexpected source archive arrays")
            for key in UNCHANGED_KEYS:
                chunks[key].append(archive[key])
            if not np.array_equal(archive["score"], audit.score.to_numpy(np.float32)):
                raise ValueError("Source targets and game audits differ")
        counts[split] = len(audit)
        offset += len(audit)
        audits.append(audit)
        files.extend([source / f"{split}.npz", source / f"{split}_audit.parquet"])
    games = pd.concat(audits, ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if games.game_id.duplicated().any():
        raise ValueError("Source games overlap between splits")
    games["source_cohort_index"] = np.arange(len(games))
    source_order = games.archive_index.to_numpy()
    unchanged = {key: np.concatenate(values)[source_order] for key, values in chunks.items()}
    slots = pd.read_parquet(source / "player_minutes_audit.parquet")
    if (set(slots.game_id) != set(games.game_id)
            or slots.duplicated(["game_id", "side", "slot"]).any()
            or slots.duplicated(["game_id", "player_id"]).any()):
        raise ValueError("Source player audit is not aligned to the retained game cohort")
    keys, raw, names, binary, quality = clean_raw_profiles(slots, profiles, feature_plan)
    if names != manifest["feature_names"]:
        raise ValueError("Raw source feature order differs from frozen whole-game inputs")
    files.extend([source / name for name in ("player_minutes_audit.parquet", "feature_manifest.json",
        "source_preparation_config.json", "split_manifest.json", "preprocessing.json")])
    files.extend([profiles, profiles.parent / "feature_manifest.json", feature_plan])
    return dict(games=games, slots=slots, keys=keys, raw=raw, names=names, binary=binary,
                quality=quality, unchanged=unchanged, counts=counts, manifest=manifest,
                source_dir=source, source_sha256={str(path): _hash(path) for path in files})


def prepare_seed(bundle, output_dir, seed):
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise ValueError(f"Use a fresh shuffled data directory: {destination}")
    games, slots, keys = bundle["games"], bundle["slots"], bundle["keys"]
    indices = shuffled_indices(len(games), seed, bundle["counts"])
    train_games = set(games.iloc[indices["train"]].game_id)
    train_keys = set(map(tuple, slots.loc[slots.game_id.isin(train_games), KEYS].to_numpy()))
    state, normalized, records = fit_training_profiles(bundle["raw"], keys, train_keys, bundle["names"], bundle["binary"])
    key_lookup = {tuple(row): i for i, row in enumerate(keys[KEYS].to_numpy())}
    slot_groups = {game_id: group for game_id, group in slots.groupby("game_id", sort=False)}
    all_slot_rows = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-shuffled-games-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        for split, positions in indices.items():
            rows = games.iloc[positions].copy().reset_index(drop=True)
            rows["split"] = split
            rows["array_index"] = np.arange(len(rows))
            output = {key: values[positions].copy() for key, values in bundle["unchanged"].items()}
            nslots = output["home_weights"].shape[1]
            output.update({side: np.zeros((len(rows), nslots, len(bundle["names"])), np.float32) for side in ("home", "away")})
            for row_index, game in rows.iterrows():
                group = slot_groups[game.game_id].copy()
                group["split"], group["array_index"] = split, row_index
                group["source_cohort_index"] = int(game.source_cohort_index)
                for side in ("home", "away"):
                    roster = group.loc[group.side.eq(side)].sort_values("slot")
                    slots_array = roster.slot.to_numpy(np.int64)
                    if not np.array_equal(slots_array, np.arange(len(roster))):
                        raise ValueError("Roster audit slots must be contiguous")
                    profile_positions = np.array([key_lookup[tuple(key)] for key in roster[KEYS].to_numpy()], np.int64)
                    output[side][row_index, slots_array] = normalized[profile_positions]
                    if not np.array_equal(output[side + "_weights"][row_index, slots_array], roster.minute_share.to_numpy(np.float32)):
                        raise ValueError("Retained minute shares disagree with original player audit")
                all_slot_rows.append(group)
            for side in ("home", "away"):
                weight = output[side + "_weights"]
                if (np.any(weight < 0) or not np.allclose(weight.sum(1), 1, atol=1e-6, rtol=0)
                        or np.any(output[side][weight == 0] != 0)):
                    raise ValueError("Invalid minute shares/padding")
            if not all(np.isfinite(values).all() for values in output.values()):
                raise ValueError("Shuffled arrays must be finite")
            np.savez_compressed(staging / f"{split}.npz", **output)
            np.save(staging / f"{split}_source_indices.npy", positions, allow_pickle=False)
            rows.to_parquet(staging / f"{split}_audit.parquet", index=False)
        assignment = pd.concat([pd.read_parquet(staging / f"{split}_audit.parquet") for split in SPLITS], ignore_index=True)
        assignment.to_parquet(staging / "games_audit.parquet", index=False)
        pd.concat(all_slot_rows, ignore_index=True).to_parquet(staging / "player_minutes_audit.parquet", index=False)
        # Compact raw cache makes train-only fitting independently replayable.
        np.save(staging / "raw_profiles.npy", bundle["raw"], allow_pickle=False)
        keys.to_parquet(staging / "profile_keys.parquet", index=False)
        _write(staging / "preprocessing.json", state)
        _write(staging / "training_profile_keys.json", records)
        feature_manifest = dict(bundle["manifest"], preprocessing_refit=True,
            constant_features_kept=state["constant_features"],
            preprocessing_fit_partition="new_train_unique_profiles", baseline_data_dir=str(bundle["source_dir"]))
        _write(staging / "feature_manifest.json", feature_manifest)
        _write(staging / "split_manifest.json", dict(protocol="random_game_permutation", seed=int(seed),
            sample_unit="game", split_game_counts=bundle["counts"], game_assignments_unchanged=False,
            same_date_games_kept_together=False, retained_cohort_unchanged=True,
            game_order="Canonical source cohort sorted by game_date/game_id, then np.random.default_rng(seed).permutation",
            shuffled_before_splitting=True, stratified=False))
        _write(staging / "coverage_report.json", dict(eligible_games=len(games), feature_count=len(bundle["names"]),
            unique_profiles=len(keys), unique_training_profiles=len(records), split_game_counts=bundle["counts"],
            quality_mask_counts=bundle["quality"], all_original_retained_games_used_once=True))
        _write(staging / "config.json", dict(generated_by=GENERATED_BY, seed=int(seed), source_dir=str(bundle["source_dir"]),
            output_dir=str(destination), analysis_mode="retrospective_same_season_end", forecasting_appropriate=False,
            clipping_percentiles=[.5, 99.5], minimum_rate_minutes=30.,
            preprocessing_fit_partition="new_train_unique_profiles", source_sha256=bundle["source_sha256"],
            source_cohort_size=len(games), unchanged_inputs=list(UNCHANGED_KEYS),
            output_sha256={name: _hash(staging / name) for name in [
                *(f"{split}.npz" for split in SPLITS), *(f"{split}_audit.parquet" for split in SPLITS),
                "raw_profiles.npy", "profile_keys.parquet", "preprocessing.json", "training_profile_keys.json"]}))
        os.replace(staging, destination)
    return dict(seed=int(seed), data_dir=str(destination), counts=bundle["counts"],
                training_unique_profiles=len(records))


def prepare_all(output_dir=DEFAULT_OUTPUT, seeds=(42, 43, 44), source_dir=DEFAULT_SOURCE):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Require distinct nonempty seeds")
    bundle = load_source(source_dir)
    results = []
    for seed in seeds:
        result = prepare_seed(bundle, Path(output_dir) / f"seed_{seed}", seed)
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    prepare_all(**vars(args))


if __name__ == "__main__":
    main()
