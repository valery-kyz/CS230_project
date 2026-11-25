"""Read prepared stint tensors and weighting metadata without changing their rows.

Player preprocessing is reused exactly as saved by the project pipeline. The
regression label is the source point difference, independent of legacy outcome
labels that may also be present in the archive.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "project/data/processed/stints_6seasons_unfiltered_features_v2"
RANDOM_SPLIT_POLICIES = {"random_stint_once", "random_stint_once_subset"}


@dataclass(frozen=True)
class StintSplit:
    features: dict[str, np.ndarray]
    target: np.ndarray
    metadata: dict[str, np.ndarray]
    game_ids: np.ndarray
    dates: np.ndarray
    stint_ids: np.ndarray
    split: str
    split_policy: str = "chronological"
    split_manifest_id: str | None = None
    source_row_indices: np.ndarray | None = None
    shuffled_row_indices: np.ndarray | None = None
    source_count: int | None = None
    retained_count: int | None = None

    def __len__(self) -> int:
        return len(self.target)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _numbers(audit, columns, split):
    try:
        values = audit[columns].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{split}: audit {columns} must be numeric") from error
    _require(np.isfinite(values).all(), f"{split}: audit {columns} must be finite")
    return values


def _split_policy(summary):
    policy = summary.get("split_policy", "chronological")
    _require(policy in {"chronological", *RANDOM_SPLIT_POLICIES}, "Unknown prepared split policy")
    if policy in RANDOM_SPLIT_POLICIES:
        _require(summary.get("shuffle_once") is True and summary.get("training_order") == "fixed",
                 "Random-stint policy requires one shuffle and fixed training order")
        seed = summary.get("split_seed")
        _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
                 "Random-stint policy requires a nonnegative integer split_seed")
        identifier = summary.get("split_manifest_id")
        _require(isinstance(identifier, str) and len(identifier) == 64
                 and all(character in "0123456789abcdef" for character in identifier),
                 "Random-stint policy requires a SHA256 split_manifest_id")
        counts = [summary.get("counts", {}).get(name, {}).get("examples") for name in ("train", "dev", "test")]
        _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in counts),
                 "Random-stint policy requires positive counts for all partitions")
        _require(sum(counts) == summary.get("retained_stints"), "Random-stint counts must cover every retained row")
        if policy == "random_stint_once":
            _require(sum(counts) == summary.get("source_stints"),
                     "Random-stint partition counts must cover every retained source row")
        else:
            parent_identifier = summary.get("parent_split_manifest_id")
            _require(isinstance(parent_identifier, str) and len(parent_identifier) == 64
                     and all(character in "0123456789abcdef" for character in parent_identifier),
                     "Filtered random partitions require a SHA256 parent_split_manifest_id")
            parent = [summary.get("parent_counts", {}).get(name, {}).get("examples") for name in ("train", "dev", "test")]
            _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in parent)
                     and sum(parent) == summary.get("source_stints")
                     and all(child <= original for child, original in zip(counts, parent)),
                     "Filtered random partitions require valid parent_counts")
            _require(summary.get("stint_policy") == "duration_gte", "Random subsets require the explicit duration policy")
    return policy


def validate_stint_policy(summary):
    """Accept the original all-row contract or an explicit all-split duration cutoff."""
    source, retained = summary.get("source_stints"), summary.get("retained_stints")
    if summary.get("stint_policy") == "all":
        _require(summary.get("excluded_stints", 0) == 0, "All-stints summary declares excluded rows")
        if source is not None and retained is not None:
            _require(source == retained, "All-stints summary source and retained counts disagree")
        return None
    _require(summary.get("stint_policy") == "duration_gte", "Require an all-stints dataset or explicit duration_gte policy")
    seconds = summary.get("min_stint_seconds_inclusive")
    _require(isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
             and np.isfinite(seconds) and seconds > 0, "Require a positive inclusive duration cutoff")
    _require(summary.get("filter_applies_to") == ["train", "dev", "test"], "Duration cutoff must apply to all three splits")
    _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in (source, retained))
             and source >= retained and summary.get("excluded_stints") == source-retained,
             "Duration-filtered source, retained and excluded counts disagree")
    return float(seconds)


def _assignment_values(audit, summary, split):
    """Validate small identity/provenance columns independently of player tensors."""
    policy = _split_policy(summary)
    required = {"game_id", "stint_id", "game_date", "array_index"}
    if policy in RANDOM_SPLIT_POLICIES:
        required |= {"source_row_index", "source_split", "source_array_index", "shuffled_row_index", "split"}
    _require(required <= set(audit), f"{split}: audit is missing stint assignment/provenance columns")
    count = len(audit)
    _require(count > 0 and np.array_equal(audit.array_index.to_numpy(), np.arange(count)),
             f"{split}: audit array_index does not match tensor order")
    declared = summary.get("counts", {}).get(split, {}).get("examples")
    _require(isinstance(declared, int) and not isinstance(declared, bool) and declared == count,
             f"{split}: summary example count disagrees with tensors")
    _require(not audit[list(required)].isna().any().any(), f"{split}: missing game, stint or date/provenance metadata")
    game_ids, stint_ids = audit.game_id.astype(str).to_numpy(), audit.stint_id.astype(str).to_numpy()
    _require(all(value.strip() for value in (*game_ids, *stint_ids)), f"{split}: empty game or stint identifiers")
    _require(not pd.DataFrame({"game_id": game_ids, "stint_id": stint_ids}).duplicated().any(),
             f"{split}: duplicate game/stint identifiers")
    if "split" in audit:
        _require(audit.split.eq(split).all(), f"{split}: audit split labels disagree")
    dates = pd.to_datetime(audit.game_date, errors="raise", utc=True).dt.tz_convert(None).dt.normalize()
    _require(not dates.isna().any() and (policy in RANDOM_SPLIT_POLICIES or dates.is_monotonic_increasing),
             f"{split}: game dates must be complete and chronological unless random-stint policy is explicit")
    values = dict(game_ids=game_ids, stint_ids=stint_ids, dates=dates.to_numpy(dtype="datetime64[ns]"), split=split,
                  split_policy=policy, split_manifest_id=None, source_row_indices=None,
                  shuffled_row_indices=None, source_count=None, retained_count=None)
    if policy in RANDOM_SPLIT_POLICIES:
        assignment_counts = summary["parent_counts"] if policy == "random_stint_once_subset" else summary["counts"]
        counts = {name: assignment_counts[name]["examples"] for name in ("train", "dev", "test")}
        offsets = dict(train=0, dev=counts["train"], test=counts["train"] + counts["dev"])
        provenance = _numbers(audit, ["source_row_index", "source_array_index", "shuffled_row_index"], split)
        _require(np.all(provenance >= 0) and np.all(provenance == np.floor(provenance)),
                 f"{split}: source/shuffle indices must be nonnegative integers")
        _require(np.all(provenance < summary["source_stints"]), f"{split}: source/shuffle indices exceed source row count")
        source_rows, source_arrays, shuffled_rows = provenance.astype(np.int64).T
        _require(audit.source_split.isin(counts).all(), f"{split}: unknown original source_split")
        source_offsets = audit.source_split.map(offsets).to_numpy(np.int64)
        source_counts = audit.source_split.map(counts).to_numpy(np.int64)
        _require(np.all(source_arrays < source_counts) and np.array_equal(source_rows, source_offsets + source_arrays),
                 f"{split}: source_row_index disagrees with original split/array index")
        _require(len(np.unique(source_rows)) == count, f"{split}: duplicate source_row_index assignments")
        if policy == "random_stint_once_subset":
            _require(np.all(np.diff(shuffled_rows) > 0) and np.all(shuffled_rows >= offsets[split])
                     and np.all(shuffled_rows < offsets[split] + counts[split]),
                     f"{split}: subset must preserve its parent split and one-time order")
        else:
            _require(np.array_equal(shuffled_rows, offsets[split] + np.arange(count)),
                     f"{split}: shuffled_row_index does not preserve the one-time permutation order")
        values.update(split_manifest_id=summary["split_manifest_id"], source_row_indices=source_rows,
                      shuffled_row_indices=shuffled_rows, source_count=summary["source_stints"],
                      retained_count=summary["retained_stints"])
    return values


def load_split(directory, split, feature_count=507, *, use_context=False) -> StintSplit:
    """Load only the requested partition; reject bad data instead of dropping it."""
    _require(split in {"train", "dev", "test"}, "Unknown split; use train, dev or test")
    _require(isinstance(feature_count, int) and not isinstance(feature_count, bool) and feature_count > 0,
             "feature_count must be a positive integer")
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    _split_policy(summary)
    cutoff = validate_stint_policy(summary)

    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        required_arrays = {"home", "away", "margin", "duration_seconds"}
        if use_context:
            required_arrays.add("context")
        _require(required_arrays <= set(archive.files), f"{split}: archive is missing player tensors, margin or duration")
        arrays = {key: archive[key] for key in required_arrays}
    home, away = arrays["home"], arrays["away"]
    _require(home.ndim == 3 and home.shape == away.shape and home.shape[1:] == (5, feature_count)
             and len(home) > 0, f"{split}: require matching nonempty (N, 5, {feature_count}) player tensors")
    count = len(home)
    _require(all(value.dtype == np.float32 and np.isfinite(value).all() for value in arrays.values()),
             f"{split}: player tensors, margins and durations must be finite float32 arrays")
    _require(arrays["margin"].shape == arrays["duration_seconds"].shape == (count,),
             f"{split}: margin and duration arrays must have one value per stint")
    _require(np.all(arrays["duration_seconds"] > 0), f"{split}: stint durations must be positive")
    if cutoff is not None:
        _require(np.all(arrays["duration_seconds"] >= cutoff), f"{split}: duration must be at least {cutoff} seconds")

    audit = pd.read_parquet(directory / f"{split}_audit.parquet")
    required_columns = {"game_id", "stint_id", "game_date", "array_index", "home_points", "away_points",
                        "duration_seconds", "start_period", "start_seconds_remaining", "start_home_points",
                        "start_away_points", "starters_on_court"}
    _require(required_columns <= set(audit), f"{split}: audit is missing required identifiers or weighting metadata")
    _require(len(audit) == count, f"{split}: tensor and audit row counts disagree")
    assignments = _assignment_values(audit, summary, split)

    points = _numbers(audit, ["home_points", "away_points"], split)
    _require(np.all(points >= 0) and np.all(points == np.floor(points)), f"{split}: invalid stint point totals")
    margin = points[:, 0] - points[:, 1]
    _require(np.array_equal(arrays["margin"], margin), f"{split}: archive margin differs from audit point difference")
    duration = _numbers(audit, ["duration_seconds"], split)[:, 0]
    if cutoff is not None:
        _require(np.all(duration >= cutoff), f"{split}: audit duration must be at least {cutoff} seconds")
    _require(np.all(duration > 0) and np.allclose(arrays["duration_seconds"], duration, rtol=1e-6, atol=1e-5),
             f"{split}: archive duration differs from audit duration")
    start = _numbers(audit, ["start_home_points", "start_away_points", "start_period", "start_seconds_remaining"], split)
    _require(np.all(start[:, :2] >= 0) and np.all(start[:, :3] == np.floor(start[:, :3]))
             and np.all(start[:, 2] >= 1) and np.all(start[:, 3] >= 0)
             and np.all(start[:, 3] <= np.where(start[:, 2] <= 4, 720., 300.)),
             f"{split}: invalid starting score, period or clock")
    starters = _numbers(audit, ["starters_on_court"], split)[:, 0]
    _require(np.all(starters >= 0) and np.all(starters <= 10) and np.all(starters == np.floor(starters)),
             f"{split}: starter counts must be integers from zero to ten")
    metadata = dict(duration_seconds=duration, start_period=start[:, 2], start_seconds_remaining=start[:, 3],
                    start_score_margin=start[:, 0] - start[:, 1], starters_on_court=starters)
    metadata = {key: value.astype(np.float32) for key, value in metadata.items()}
    _require(all(np.isfinite(value).all() for value in metadata.values()),
             f"{split}: weighting metadata exceed float32 range")
    features = {"home": home, "away": away}
    if use_context:
        _require("start_tenths" in audit, f"{split}: starting clock context requires start_tenths")
        elapsed = _numbers(audit, ["start_tenths"], split)[:, 0] / 600. / 48.
        expected = np.column_stack((metadata["start_score_margin"] / 20., elapsed)).astype(np.float32)
        context = arrays["context"]
        _require(context.shape == (count, 2) and np.all(elapsed >= 0)
                 and np.allclose(context, expected, rtol=1e-6, atol=1e-6),
                 f"{split}: context differs from starting score and elapsed clock")
        features["context"] = context
    return StintSplit(features=features, target=arrays["margin"].reshape(-1, 1), metadata=metadata, **assignments)


def check_split_separation(*splits: StintSplit) -> None:
    """Keep temporal defaults; explicit random partitions must have disjoint rows."""
    if not splits:
        return
    policy = splits[0].split_policy
    _require(policy in {"chronological", *RANDOM_SPLIT_POLICIES}
             and all(split.split_policy == policy for split in splits), "Split policies differ or are unknown")
    seen_games, seen_stints, seen_source_rows, previous_date = set(), set(), set(), None
    for split in splits:
        count = len(split.game_ids)
        _require(count > 0 and split.game_ids.shape == split.dates.shape == split.stint_ids.shape == (count,),
                 f"{split.split}: incomplete game/date assignments")
        if isinstance(split, StintSplit):
            _require(len(split) == count, f"{split.split}: targets and row assignments differ in length")
        _require(not np.isnat(split.dates).any() and (policy in RANDOM_SPLIT_POLICIES
                 or np.all(split.dates[:-1] <= split.dates[1:])),
                 f"{split.split}: game dates must be complete and chronological")
        games = set(split.game_ids)
        keys = set(zip(split.game_ids, split.stint_ids))
        _require(len(keys) == count, f"{split.split}: duplicate game/stint identifiers")
        if policy == "chronological":
            _require(not seen_games.intersection(games), "Games overlap across splits")
            _require(previous_date is None or split.dates.min() > previous_date,
                     "Splits must have strictly ordered, disjoint game dates")
        else:
            _require(split.split_manifest_id is not None and split.split_manifest_id == splits[0].split_manifest_id
                     and split.source_count == splits[0].source_count, "Random split manifests differ")
            _require(split.source_row_indices is not None and split.shuffled_row_indices is not None
                     and split.source_row_indices.shape == split.shuffled_row_indices.shape == (count,),
                     f"{split.split}: missing one-time shuffle indices")
            indices = set(split.source_row_indices.tolist())
            _require(len(indices) == count and not seen_source_rows.intersection(indices),
                     "Source rows overlap across random-stint splits")
            _require(not seen_stints.intersection(keys), "Stint identities overlap across random-stint splits")
            seen_source_rows.update(indices)
        seen_games.update(games)
        seen_stints.update(keys)
        previous_date = split.dates.max()
    if policy in RANDOM_SPLIT_POLICIES and len(splits) == 3 and {split.split for split in splits} == {"train", "dev", "test"}:
        ordered = sorted(splits, key=lambda split: ("train", "dev", "test").index(split.split))
        permutation = np.concatenate([split.source_row_indices for split in ordered]).astype("<i8")
        positions = np.concatenate([split.shuffled_row_indices for split in ordered])
        if policy == "random_stint_once":
            _require(len(permutation) == splits[0].source_count
                     and np.array_equal(np.sort(permutation), np.arange(len(permutation)))
                     and np.array_equal(positions, np.arange(len(permutation))), "Random partitions do not cover one complete permutation")
        else:
            _require(len(permutation) == splits[0].retained_count
                     and all(split.retained_count == splits[0].retained_count for split in splits)
                     and np.all(np.diff(positions) > 0), "Random subset coverage or order differs")
        _require(hashlib.sha256(permutation.tobytes()).hexdigest() == splits[0].split_manifest_id,
                 "Random split permutation differs from split_manifest_id")


def check_audit_split_separation(directory, splits=("train", "dev", "test")) -> None:
    """Check identities and policy from small audits, without loading tensors."""
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    validate_stint_policy(summary)
    policy = _split_policy(summary)
    columns = ["game_id", "stint_id", "game_date", "array_index", "split"]
    if policy in RANDOM_SPLIT_POLICIES:
        columns += ["source_row_index", "source_split", "source_array_index", "shuffled_row_index"]
    assignments = [SimpleNamespace(**_assignment_values(pd.read_parquet(directory / f"{split}_audit.parquet", columns=columns),
                                                       summary, split)) for split in splits]
    check_split_separation(*assignments)
