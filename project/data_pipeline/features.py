"""Train-only preprocessing for unique full-game player profiles (N, F).

This fitter excludes roster padding entirely. Feature names remain fixed;
constant or wholly missing training fields use scale one and are recorded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from project.download.catalog import correct_feature_descriptor
except ModuleNotFoundError:
    if not __package__:
        # Preserve prepare.py's direct-file entry point as well as module runs.
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from download.catalog import correct_feature_descriptor

CLEANING_VERSION = 2
CLEANING_POLICY = "profiles_v2"


def fit_preprocessor(values, feature_names, binary_features=(), *, fixed_ranges=None,
                     clip_percentiles=(0.5, 99.5)) -> dict:
    x = np.asarray(values, dtype=np.float64)
    names, binary = list(feature_names), list(binary_features)
    ranges = dict(fixed_ranges or {})
    if (x.ndim != 2 or not len(x) or x.shape[1] != len(names) or not names
            or len(names) != len(set(names)) or len(binary) != len(set(binary))
            or not set(binary) <= set(names) or not set(ranges) <= set(names)
            or set(ranges) & set(binary) or np.isinf(x).any()):
        raise ValueError("Expected a nonempty 2D profile matrix with distinct aligned feature policies")
    limits = np.asarray(clip_percentiles, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 <= limits[0] < limits[1] <= 100:
        raise ValueError("Clipping percentiles must satisfy 0 <= lower < upper <= 100")
    if any(isinstance(v, bool) or not np.isfinite(v) or v <= 0 for v in ranges.values()):
        raise ValueError("Fixed ranges must be positive finite upper bounds")
    state = {"version": 1, "feature_names": names, "binary_features": binary,
        "fixed_ranges": ranges, "clip_percentiles": limits.tolist(), "clipping_bounds": {},
        "impute_values": [], "centers": [], "scales": [], "observed_counts": [],
        "missing_counts": [], "constant_features": [], "all_missing_features": [],
        "training_unique_profiles": len(x), "fit_scope": "Unique exact training season/phase/player keys only; no roster padding.",
        "ddof": 0, "constant_policy": "Keep every selected column; constant/all-missing training columns use scale one."}
    for i, name in enumerate(names):
        column = x[:, i]
        observed = column[np.isfinite(column)]
        state["observed_counts"].append(len(observed))
        state["missing_counts"].append(len(x)-len(observed))
        if name in binary and np.any(~np.isin(observed, [0, 1])):
            raise ValueError(f"Binary feature contains values outside 0/1: {name}")
        if name in ranges and np.any((observed < 0) | (observed > ranges[name])):
            raise ValueError(f"Fixed-range feature exceeds its known bounds: {name}")
        if len(observed) and name not in binary and name not in ranges:
            lower, upper = np.percentile(observed, limits)
            state["clipping_bounds"][name] = [float(lower), float(upper)]
            observed = np.clip(observed, lower, upper)
        if not len(observed):
            impute, center, scale = 0.0, 0.0, 1.0
            state["all_missing_features"].append(name)
            state["constant_features"].append(name)
        elif name in binary:
            impute = float(np.count_nonzero(observed) > len(observed)/2)
            center, scale = 0.0, 1.0
            if np.min(observed) == np.max(observed): state["constant_features"].append(name)
        elif name in ranges:
            impute, center, scale = float(observed.mean()), 0.0, float(ranges[name])
            if np.min(observed) == np.max(observed): state["constant_features"].append(name)
        else:
            impute = center = float(observed.mean())
            variance = float(np.square(observed-center).sum()/len(x))
            scale = float(np.sqrt(variance))
            if scale == 0:
                scale = 1.0
                state["constant_features"].append(name)
        state["impute_values"].append(impute)
        state["centers"].append(center)
        state["scales"].append(scale)
    return state


def transform(values, state: dict) -> np.ndarray:
    """Apply the training state once, preserving NaNs as imputation cases."""
    x = np.array(values, dtype=np.float64, copy=True)
    names = state.get("feature_names", [])
    if x.ndim != 2 or x.shape[1] != len(names) or not names or np.isinf(x).any():
        raise ValueError("Expected a 2D profile matrix aligned with the fitted feature order")
    vectors = {key: np.asarray(state.get(key), dtype=float) for key in ("impute_values", "centers", "scales")}
    if any(v.shape != (len(names),) or not np.isfinite(v).all() for v in vectors.values()) or np.any(vectors["scales"] <= 0):
        raise ValueError("Invalid finite preprocessing state")
    for i, name in enumerate(names):
        valid = np.isfinite(x[:, i])
        if name in state.get("binary_features", []) and np.any(~np.isin(x[valid,i], [0,1])):
            raise ValueError(f"Invalid binary feature: {name}")
        if name in state.get("fixed_ranges", {}) and np.any((x[valid,i] < 0) | (x[valid,i] > state["fixed_ranges"][name])):
            raise ValueError(f"Invalid bounded feature: {name}")
        if name in state.get("clipping_bounds", {}):
            x[valid, i] = np.clip(x[valid, i], *state["clipping_bounds"][name])
        x[~valid, i] = vectors["impute_values"][i]
    x = ((x-vectors["centers"])/vectors["scales"]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Preprocessing produced nonfinite values")
    return x


def clean_profiles(frame, names, metadata, minimum_minutes=30.0):
    """Mask invalid observations while preserving genuine measured zeroes.

    Source metadata specifies each field's units and actual denominator. No
    full-season profile is lagged: that is the explicit retrospective contract.
    Rounded per-game zero attempts are never mistaken for exact zero attempts.
    """
    numeric = frame[names].apply(pd.to_numeric, errors="coerce").astype(float)
    for name in names:
        info = correct_feature_descriptor(metadata.get(name, {}))
        values = numeric[name].to_numpy(copy=True)
        initial = np.isfinite(values)
        values[~initial] = np.nan
        values[np.abs(values) > np.finfo(np.float32).max] = np.nan
        kind, unit = info.get("kind"), info.get("unit")
        metric = info.get("metric", name.rsplit("_", 1)[-1]).upper()
        if kind in {"count", "rate", "percentage", "signed_delta"}:
            games_column = info.get("exposure_games_column")
            if games_column in frame:
                gp = pd.to_numeric(frame[games_column], errors="coerce").to_numpy(float)
                values[~(np.isfinite(gp) & (gp > 0))] = np.nan
            elif games_column:
                values[:] = np.nan
            if kind in {"rate", "percentage", "signed_delta"} or unit == "per_100_possessions":
                minutes_column = info.get("exposure_minutes_column")
                formula = info.get("exposure_minutes_formula")
                if minutes_column in frame and formula in {"games_times_minutes", "minutes_total"}:
                    minutes = pd.to_numeric(frame[minutes_column], errors="coerce").to_numpy(float)
                    if formula == "games_times_minutes":
                        if games_column not in frame:
                            minutes = np.full(len(frame), np.nan)
                        else:
                            minutes = minutes * pd.to_numeric(frame[games_column], errors="coerce").to_numpy(float)
                    values[~(np.isfinite(minutes) & (minutes >= minimum_minutes))] = np.nan
                elif minutes_column and formula in {"games_times_minutes", "minutes_total"}:
                    values[:] = np.nan
        if kind in {"count", "exposure"}:
            values[values < 0] = np.nan
        if unit in {"points_per_drive", "points_per_touch"}:
            values[values < 0] = np.nan
        if kind == "physical":
            values[values <= 0] = np.nan
        if kind == "position" or name.startswith("POSITION_"):
            values[~np.isin(values, [0, 1])] = np.nan
        if kind == "percentage" and unit in {"fraction", "percent"}:
            maximum = 100.0 if unit == "percent" else 1.5 if metric.endswith(("EFG_PCT", "EFF_FG_PCT", "TS_PCT")) else 1.0
            values[(values < 0) | (values > maximum)] = np.nan
        if "AVG_SPEED" in metric or name.startswith("track_speeddistance_AVG_SPEED"):
            values[(values < 0) | (values > 15)] = np.nan
        # Counts in Totals mode provide a real zero-denominator proof. Source
        # profiles assembled from multiple sources or rounded PerGame fields do not.
        if info.get("per_mode") == "Totals":
            for suffix, replacement in (("_FG3_PCT", "_FG3A"), ("_FG2_PCT", "_FG2A"),
                                        ("_FG_PCT", "_FGA"), ("_FT_PCT", "_FTA"), ("_EFG_PCT", "_FGA")):
                if name.endswith(suffix):
                    denominator = name[:-len(suffix)] + replacement
                    if denominator in frame:
                        attempts = pd.to_numeric(frame[denominator], errors="coerce").to_numpy(float)
                        values[~(np.isfinite(attempts) & (attempts > 0))] = np.nan
                    break
        numeric[name] = values
    return numeric
