"""Independently check the saved training-only normalization mathematics.

This reads small profile/audit tables and saved preprocessing state, never the
prepared player tensors. Source validity masking is reused, while percentile,
imputation, variance and normalization calculations are implemented here rather
than calling fit_preprocessor(), transform() or profile_vectors().
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles

EXPERIMENT = Path(__file__).resolve().parent
REPOSITORY = EXPERIMENT.parents[1]
PROJECT = REPOSITORY / "project"
KEYS = ["season", "season_type", "player_id"]


def _json(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def training_profile_keys(audit):
    """Keep each exact player/season/phase key once, regardless of appearances."""
    parts = []
    for side in ("home", "away"):
        for slot in range(1, 6):
            column = f"{side}_player_{slot}_id"
            part = audit[["season", "season_type", column]].rename(columns={column: "player_id"})
            part = part.drop_duplicates()
            part["player_id"] = part.player_id.astype(np.int64)
            parts.append(part)
    return pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(KEYS).reset_index(drop=True)


def audit_normalization(data_dir, raw_dir, output_dir):
    data_dir, raw_dir, output_dir = map(Path, (data_dir, raw_dir, output_dir))
    plan = _json(PROJECT / "data/feature_plan.json")
    state = _json(data_dir / "preprocessing.json")
    source_manifest = _json(raw_dir / "profiles/feature_manifest.json")
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    _require(state["feature_names"] == names, "Saved feature order differs from the feature plan")
    _require(len(candidates) == plan["missing_fraction_denominator"], "Wrong missing-fraction denominator")
    player_columns = [f"{side}_player_{slot}_id" for side in ("home", "away") for slot in range(1, 6)]
    train_audit = pd.read_parquet(data_dir / "train_audit.parquet", columns=["season", "season_type", *player_columns])
    needed = training_profile_keys(train_audit)
    source = pd.read_parquet(raw_dir / "profiles/profiles.parquet")
    source["player_id"] = source.player_id.astype(np.int64)
    _require(not source.duplicated(KEYS).any(), "Duplicated raw player profile keys")
    source = source.merge(needed, on=KEYS, how="inner", validate="one_to_one")
    source_index = pd.MultiIndex.from_frame(source[KEYS])
    requested = pd.MultiIndex.from_frame(needed)
    cleaned = clean_profiles(source, candidates, source_manifest["features"], minimum_minutes=30.)
    frame = cleaned.set_axis(source_index).reindex(requested)
    frame["has_season_profile"] = (source_index.get_indexer(requested) >= 0).astype(float)
    # The denominator is all 592 source candidates, before choosing 505 stats.
    # Select candidates explicitly so the newly added presence flag is excluded.
    frame["season_stats_missing_fraction"] = frame[candidates].isna().sum(axis=1).to_numpy(float) / len(candidates)
    # The preparation pipeline quantizes source values to float32 before fitting.
    values = frame[names].to_numpy(np.float32).astype(np.float64)
    count = len(values)
    _require(count == state["training_unique_profiles"], "Unique training-profile count differs from saved state")
    metadata = source_manifest["features"]
    expected_binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
                       or name.startswith("POSITION_") or name == "has_season_profile"]
    _require(state["binary_features"] == expected_binary, "Unexpected binary feature policy")
    _require(state["fixed_ranges"] == {"season_stats_missing_fraction": 1.}, "Unexpected fixed-range feature policy")
    _require(state["clip_percentiles"] == [0.5, 99.5] and state["ddof"] == 0,
             "Unexpected clipping percentile or variance convention")

    impute, centers, scales, observed_counts, missing_counts = [], [], [], [], []
    clipping = {}
    constants, all_missing = [], []
    rows = []
    normalized = np.empty_like(values)
    for index, name in enumerate(names):
        column = values[:, index]
        present = np.isfinite(column)
        observed = column[present].copy()
        observed_counts.append(int(present.sum()))
        missing_counts.append(int((~present).sum()))
        policy = "binary" if name in expected_binary else "fixed_range" if name in state["fixed_ranges"] else "continuous"
        bounds = None
        if len(observed) and policy == "continuous":
            bounds = np.percentile(observed, [0.5, 99.5])
            clipping[name] = bounds.tolist()
            observed = np.minimum(np.maximum(observed, bounds[0]), bounds[1])
        if not len(observed):
            replacement, center, scale = 0., 0., 1.
            all_missing.append(name)
            constants.append(name)
        elif policy == "binary":
            _require(np.isin(observed, [0., 1.]).all(), f"Nonbinary observation in {name}")
            replacement = float(np.count_nonzero(observed) > len(observed) / 2)
            center, scale = 0., 1.
            if observed.min() == observed.max():
                constants.append(name)
        elif policy == "fixed_range":
            _require(np.all((observed >= 0.) & (observed <= 1.)), f"Out-of-range missing fraction in {name}")
            replacement, center, scale = float(observed.mean()), 0., 1.
            if observed.min() == observed.max():
                constants.append(name)
        else:
            replacement = center = float(observed.mean())
            # Mean-imputed values contribute zero centered error. The denominator
            # includes ALL unique training rows, including missing observations.
            scale = float(np.sqrt(np.sum((observed - center) ** 2) / count))
            if scale == 0.:
                scale = 1.
                constants.append(name)
        impute.append(replacement)
        centers.append(center)
        scales.append(scale)
        filled = np.full(count, replacement)
        filled[present] = observed
        normalized[:, index] = (filled - center) / scale
        rows.append(dict(
            feature=name, policy=policy, observed=int(present.sum()), missing=int((~present).sum()),
            missing_fraction=float((~present).mean()),
            clip_lower=None if bounds is None else float(bounds[0]),
            clip_upper=None if bounds is None else float(bounds[1]),
            impute=replacement, center=center, scale=scale,
            normalized_mean=float(normalized[:, index].mean()),
            normalized_std_ddof0=float(normalized[:, index].std(ddof=0)),
            normalized_min=float(normalized[:, index].min()),
            normalized_max=float(normalized[:, index].max()),
            normalized_max_abs=float(np.abs(normalized[:, index]).max()),
        ))

    manual = dict(impute_values=impute, centers=centers, scales=scales,
                  observed_counts=observed_counts, missing_counts=missing_counts)
    differences = {}
    for name, actual in manual.items():
        expected = np.asarray(state[name], np.float64)
        difference = np.abs(np.asarray(actual, np.float64) - expected)
        differences[name] = float(difference.max())
        _require(np.allclose(actual, expected, rtol=1e-12, atol=1e-12), f"Saved {name} differs from independent mathematics")
    _require(set(clipping) == set(state["clipping_bounds"]), "Saved clipping feature set differs")
    clip_differences = [np.max(np.abs(np.asarray(bounds) - state["clipping_bounds"][name]))
                        for name, bounds in clipping.items()]
    differences["clipping_bounds"] = float(max(clip_differences, default=0.))
    _require(differences["clipping_bounds"] <= 1e-12, "Saved clipping bounds differ from independent percentiles")
    _require(constants == state["constant_features"] and all_missing == state["all_missing_features"],
             "Saved constant or missing feature declarations differ")
    stats = pd.DataFrame(rows)
    continuous = stats.loc[(stats.policy == "continuous") & ~stats.feature.isin(constants)]
    max_mean_error = float(continuous.normalized_mean.abs().max())
    max_std_error = float((continuous.normalized_std_ddof0 - 1.).abs().max())
    _require(max_mean_error < 1e-10 and max_std_error < 1e-10,
             "Nonconstant continuous training features do not have zero mean and unit variance")
    _require(np.isfinite(normalized).all(), "Independent normalization produced nonfinite values")
    signatures = {}
    for index, name in enumerate(names):
        signature = hashlib.sha256(normalized[:, index].astype(np.float32).tobytes()).hexdigest()
        signatures.setdefault(signature, []).append(name)
    duplicate_groups = [group for group in signatures.values() if len(group) > 1]
    report = dict(
        status="passed", data_dir=str(data_dir.resolve()), raw_dir=str(raw_dir.resolve()),
        scope="Independent train-only unique-profile math; no prepared NPZ tensors loaded",
        source_masking="Reuses clean_profiles validity rules; fitting and transformation independently implemented",
        source_validity_semantics_independently_checked=False,
        limitations=[
            "Passing normalization mathematics does not validate raw metric units, metadata kinds or cleaning rules.",
            "A source-validity masking error can propagate through mathematically correct imputation and scaling.",
            "Prepared NPZ alignment and actual player tensor values require the separate tensor audit.",
            "Zero-mean/unit-variance claims apply to unique training profiles, not appearance-weighted stints or held-out data.",
        ],
        train_stints=len(train_audit), unique_training_profiles=count, raw_training_profiles_present=len(source),
        missing_training_profiles=count-len(source), source_candidate_features=len(candidates), selected_features=len(names),
        feature_policies=stats.policy.value_counts().to_dict(),
        clip_percentiles=[0.5, 99.5], missing_fraction_denominator=len(candidates),
        normalization_population="One row per exact training season/season_type/player_id; no appearance weighting",
        continuous_variance="ddof=0 after observed-only clipping and mean imputation; denominator includes missing rows",
        saved_state_max_abs_differences=differences,
        max_abs_continuous_training_mean=max_mean_error,
        max_abs_continuous_training_std_minus_one=max_std_error,
        constant_features=constants, all_missing_features=all_missing,
        maximum_abs_normalized_training_value=float(np.abs(normalized).max()),
        features_over_20_absolute_z=stats.loc[(stats.policy == "continuous") & (stats.normalized_max_abs > 20),
                                            ["feature", "observed", "missing_fraction", "normalized_max_abs"]].to_dict("records"),
        smallest_continuous_scales=continuous.nsmallest(10, "scale")[["feature", "scale", "observed", "normalized_max_abs"]].to_dict("records"),
        largest_normalized_ranges=stats.nlargest(12, "normalized_max_abs")[["feature", "policy", "observed", "normalized_max_abs"]].to_dict("records"),
        exact_duplicate_normalized_feature_groups=duplicate_groups,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(output_dir / "normalization_features.csv", index=False)
    (output_dir / "normalization_math.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/processed/stints_6seasons_unfiltered_features_v2")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data/raw_6seasons")
    parser.add_argument("--output-dir", type=Path,
                        default=EXPERIMENT / "outputs/followup_features_v2/feature_audit")
    args = parser.parse_args()
    print(json.dumps(audit_normalization(args.data_dir, args.raw_dir, args.output_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
