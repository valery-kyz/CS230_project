"""List sparse features, low-exposure estimates, and weak annual stability.

Reads unique training player-season/phase profiles before imputation/clipping.
No model, target, dev/test assignment, or prepared player tensor is read. Low
annual stability is descriptive: it includes role/team changes and real changes
in skill, and does not measure a pure random-noise fraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles
from project.download.catalog import correct_feature_descriptor
from .audit_normalization import training_profile_keys

REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43"
DEFAULT_RAW = REPO / "project/data/raw_6seasons"
DEFAULT_OUTPUT = EXPERIMENT / "outputs/shuffled_once_seed43/feature_reliability"
KEYS = ["season", "season_type", "player_id"]


def attempt_denominator(name, info, columns):
    """Return a matched shot-attempt column; opponent baseline N is unknown."""
    metric = info.get("metric", "").upper()
    family = info.get("family", "")
    if metric.startswith(("NS_", "NORMAL_")):
        return None
    replacements = (("_FG3_PCT", "_FG3A"), ("_FG2_PCT", "_FG2A"),
                    ("_FT_PCT", "_FTA"), ("_EFG_PCT", "_FGA"),
                    ("_FG_PCT", "_FGA"))
    for suffix, ending in replacements:
        if name.endswith(suffix):
            candidate = name[:-len(suffix)] + ending
            return candidate if candidate in columns else None
    if family.startswith("ptdef_"):
        special = {"LT_06_PCT": "FGA_LT_06", "LT_10_PCT": "FGA_LT_10", "GT_15_PCT": "FGA_GT_15"}
        candidate = family + "_" + special.get(metric, "")
        return candidate if candidate in columns else None
    return None


def total_attempts(frame, column, metadata):
    """Convert rounded PerGame counts using their own GP without mutation.

    The +0.05 per-game allowance is a conservative rounding sensitivity bound,
    assuming at least one decimal of source precision; it is not an exact total.
    Unit='count' takes precedence over PerMode for enriched aggregate totals.
    """
    info = correct_feature_descriptor(metadata.get(column, {}))
    estimate = pd.to_numeric(frame[column], errors="coerce").to_numpy(float, copy=True)
    estimate[~(np.isfinite(estimate) & (estimate >= 0))] = np.nan
    if info.get("unit") == "count" or info.get("per_mode") == "Totals":
        return estimate, estimate.copy(), "source_total"
    if info.get("unit") == "per_game" and info.get("per_mode") == "PerGame":
        games_column = info.get("exposure_games_column")
        if games_column in frame:
            games = pd.to_numeric(frame[games_column], errors="coerce").to_numpy(float, copy=True)
            games[~(np.isfinite(games) & (games > 0))] = np.nan
            return estimate * games, (estimate + .05) * games, "rounded_per_game_times_endpoint_GP"
    missing = np.full(len(frame), np.nan)
    return missing, missing.copy(), "unsupported_denominator_units"


def _spearman(left, right):
    if len(left) < 3 or len(np.unique(left)) < 2 or len(np.unique(right)) < 2:
        return None
    result = np.corrcoef(pd.Series(left).rank().to_numpy(), pd.Series(right).rank().to_numpy())[0, 1]
    return float(result) if np.isfinite(result) else None


def paired_stability(frame, values, min_minutes=500):
    """Compare the same player in consecutive regular seasons, never imputed."""
    part = frame.loc[frame.season_type.eq("Regular Season"), KEYS].copy()
    part["value"] = np.asarray(values, float)[frame.season_type.eq("Regular Season").to_numpy()]
    part["year"] = part.season.str[:4].astype(int)
    minutes = (pd.to_numeric(frame.base_pg_GP, errors="coerce")
               * pd.to_numeric(frame.base_pg_MIN, errors="coerce"))
    part["minutes"] = minutes.loc[part.index]
    if part.duplicated(["player_id", "year"]).any():
        raise ValueError("Duplicate player/regular-season profile")
    previous = part[["player_id", "year", "value", "minutes"]].copy()
    previous["year"] += 1
    pairs = previous.merge(part[["player_id", "year", "value", "minutes"]],
                           on=["player_id", "year"], suffixes=("_before", "_after"), validate="one_to_one")
    pairs = pairs.loc[np.isfinite(pairs.value_before) & np.isfinite(pairs.value_after)]
    high = pairs.loc[(pairs.minutes_before >= min_minutes) & (pairs.minutes_after >= min_minutes)]
    transitions = []
    for year, rows in high.groupby("year", sort=True):
        transitions.append(dict(from_season_start=int(year)-1, to_season_start=int(year), pairs=len(rows),
                                spearman=_spearman(rows.value_before, rows.value_after)))
    return dict(year_pairs=len(pairs), spearman=_spearman(pairs.value_before, pairs.value_after),
                high_exposure_pairs=len(high), high_exposure_spearman=_spearman(high.value_before, high.value_after),
                minimum_minutes_each_season=min_minutes, high_exposure_by_transition=transitions)


def _missingness(values):
    count = int((~np.isfinite(np.asarray(values, float))).sum())
    return dict(missing=count, missing_fraction=count/len(values), profiles=len(values))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _table(rows, columns):
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if value is None:
                text = "—"
            elif key.endswith("fraction"):
                text = f"{value:.1%}"
            elif isinstance(value, float):
                text = f"{value:.3f}"
            else:
                text = str(value)
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _markdown(report):
    rows = report["features"]
    sparse = sorted([row for row in rows if "missing_at_least_20_percent" in row["flags"]],
                    key=lambda row: -row["missing_fraction"])
    samples = sorted([row for row in rows if "mostly_under_20_attempts" in row["flags"]],
                     key=lambda row: -row["low_attempt_upper_under_20_fraction"])
    weak = sorted([row for row in rows if "weak_annual_stability" in row["flags"]],
                  key=lambda row: row["annual_stability"]["high_exposure_spearman"])
    weak_rows = [dict(feature=row["feature"], missing_fraction=row["missing_fraction"],
                      spearman=row["annual_stability"]["high_exposure_spearman"],
                      pairs=row["annual_stability"]["high_exposure_pairs"]) for row in weak]
    lines = ["# Stint player feature reliability audit", "",
        f"Population: **{report['training_unique_profiles']:,} unique training player-season/phase profiles** "
        f"({report['unique_players']:,} player IDs), not repeated stint appearances. All 507 selected columns retained.", "",
        "Measurements use raw/cleaned values **before imputation, clipping, and normalization**. "
        "No targets, model predictions, dev/test assignments, or prepared player tensors were read.", "",
        "## Missing data", "",
        "Missing means a source NaN/nonfinite value or an observation masked by the existing validity/30-minute rules. "
        "A genuine observed zero is not missing. Final model tensors are finite because missing entries are imputed.", "",
        f"**{len(sparse)} features have at least 20% missing values**. Raw-missing and added-by-cleaning counts are disjoint.", "",
        _table(sparse, [("feature", "Feature"), ("missing_fraction", "Missing"), ("raw_missing", "Raw missing"),
                        ("added_by_minutes", "Added by 30-min gate"), ("other_cleanup", "Other masking")]), "",
        "## Small-sample shooting estimates", "",
        "These features have at least 100 observed profiles with an available attempt denominator, "
        "and more than half of those profiles remain below 20 estimated attempts even with a +0.05-per-game rounding allowance. "
        "The denominator population includes only non-imputed observations with known exposure. Median attempts are estimates; "
        "a rounded zero does not prove zero attempts. This screening threshold is descriptive, not a removal rule.", "",
        _table(samples, [("feature", "Feature"), ("missing_fraction", "Missing"),
                         ("attempt_observations", "Observed with denominator"), ("median_attempts_estimate", "Median attempts ≈"),
                         ("low_attempt_upper_under_20_fraction", "Conservatively <20 attempts")]), "",
        "## Weak year-to-year stability", "",
        "Spearman correlation below 0.30 across at least 200 consecutive-season observations of the same player, "
        "restricted to regular seasons with at least 500 total minutes in **both** years. "
        "Only rate/percentage/signed-delta metrics are screened here. Missing pairs are excluded, never filled. "
        "Players can contribute several transitions; these are not independent players or causal/predictive importance estimates.", "",
        "Low correlation is a stability warning: role/team/opponent changes, injury, aging and sampling error all contribute. "
        "It is **not proof of pure randomness** or proof a feature is unhelpful for a stint.", "",
        _table(weak_rows, [("feature", "Feature"), ("missing_fraction", "Missing"), ("spearman", "Annual Spearman"), ("pairs", "Season pairs")]), "",
        "## Phase coverage", "",
        _table(report["phase_summary"], [("phase", "Phase"), ("profiles", "Unique profiles"),
              ("raw_source_missing_fraction", "Raw missing cells"), ("source_missing_fraction", "Cleaned missing cells"),
              ("features_at_least_20_percent_missing", "Features ≥20% missing")]), "",
        "The phase cell percentages use 505 source features; the two derived features have complete values. "
        "Conditional-bucket AGE/GP/G fields can be missing because that endpoint has no row; this does not imply the player's "
        "core age or games played is unknown. Check the complete per-feature JSON for every phase/season and exposure mapping.", "",
        "## Reproduction and limitations", "",
        "`summary.json` contains all feature measurements and source SHA256 hashes. `missingness_by_season_phase.json` "
        "contains the complete cohort breakdown. The original datasets, feature plan, cleaning, model inputs and weights are unchanged.", "",
        "Per-game denominator conversion follows saved source units and multiplies by the matched endpoint GP, "
        "not the bucket-active G field. True source totals are used directly. Opponent-normalized baseline percentages "
        "have no matched attempt denominator here. EFG and percentage differences are not modeled as binomial proportions.", "",
        "To estimate pure sampling reliability more directly, independent within-season samples or per-game event counts "
        "would be needed; this audit does not invent that information.", ""]
    return "\n".join(lines)


def run(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT):
    data, raw, output = [Path(path).resolve() for path in (data_dir, raw_dir, output_dir)]
    if output.exists():
        raise ValueError("Choose a fresh output directory for the feature audit")
    if any(output == source or output.is_relative_to(source) for source in (data, raw)):
        raise ValueError("Audit output must be separate from prepared and raw data")
    plan_path = REPO / "project/data/feature_plan.json"
    plan = json.loads(plan_path.read_text())
    state = json.loads((data / "preprocessing.json").read_text())
    metadata = json.loads((raw / "profiles/feature_manifest.json").read_text())["features"]
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    columns = [f"{side}_player_{slot}_id" for side in ("home", "away") for slot in range(1, 6)]
    assignments = pd.read_parquet(data / "train_audit.parquet", columns=["season", "season_type", *columns])
    keys = training_profile_keys(assignments)
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    if source.duplicated(KEYS).any():
        raise ValueError("Raw profile keys must be unique")
    frame = keys.merge(source, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not frame._merge.eq("both").all():
        raise ValueError("A required training player profile is absent")
    if names != state["feature_names"] or len(keys) != state["training_unique_profiles"]:
        raise ValueError("Training profiles or feature order differ from saved normalization")
    raw_values = frame[candidates].apply(pd.to_numeric, errors="coerce").astype(float)
    cleaned = clean_profiles(frame, candidates, metadata, minimum_minutes=30)
    no_minute_gate = clean_profiles(frame, candidates, metadata, minimum_minutes=0)
    for values in (raw_values, cleaned, no_minute_gate):
        values["has_season_profile"] = 1.
        values["season_stats_missing_fraction"] = cleaned[candidates].isna().sum(axis=1) / len(candidates)
    rows, cohorts = [], []
    cohort_groups = frame.groupby(["season", "season_type"], sort=True).groups
    for index, name in enumerate(names):
        info = correct_feature_descriptor(metadata.get(name, {}))
        values = cleaned[name].to_numpy(float)
        missing = _missingness(values)
        if missing["missing"] != state["missing_counts"][index]:
            raise ValueError(f"Reconstructed missingness differs from saved preprocessing: {name}")
        before = np.isfinite(raw_values[name].to_numpy(float))
        after = np.isfinite(values)
        no_gate = np.isfinite(no_minute_gate[name].to_numpy(float))
        minutes_added = int((before & no_gate & ~after).sum())
        row = dict(feature=name, family=info.get("family", "derived"), metric=info.get("metric", name),
                   kind=info.get("kind", "derived"), **missing, observed=int(after.sum()),
                   raw_missing=int((~before).sum()), added_by_minutes=minutes_added,
                   other_cleanup=int((before & ~after).sum())-minutes_added,
                   observed_zero_fraction=float((values[after] == 0).mean()) if after.any() else None,
                   flags=[])
        if missing["missing_fraction"] >= .2:
            row["flags"].append("missing_at_least_20_percent")
        for (season, phase), positions in cohort_groups.items():
            cohorts.append(dict(feature=name, season=season, phase=phase, **_missingness(values[positions])))
        row["phase_missingness"] = {str(phase): _missingness(values[positions])
                                   for phase, positions in frame.groupby("season_type").groups.items()}
        denominator = attempt_denominator(name, info, frame.columns)
        row["attempt_column"] = denominator
        if denominator:
            attempts, upper, method = total_attempts(frame, denominator, metadata)
            available = after & np.isfinite(attempts)
            count = int(available.sum())
            row.update(attempt_method=method, attempt_observations=count,
                       observed_without_denominator=int((after & ~np.isfinite(attempts)).sum()),
                       median_attempts_estimate=float(np.median(attempts[available])) if count else None,
                       low_attempt_upper_under_20_fraction=float((upper[available] < 20).mean()) if count else None,
                       low_attempt_upper_under_50_fraction=float((upper[available] < 50).mean()) if count else None)
            if count >= 100 and row["low_attempt_upper_under_20_fraction"] > .5:
                row["flags"].append("mostly_under_20_attempts")
        row["annual_stability"] = paired_stability(frame, values)
        annual = row["annual_stability"]
        if (row["kind"] in {"percentage", "rate", "signed_delta"} and annual["high_exposure_pairs"] >= 200
                and annual["high_exposure_spearman"] is not None and annual["high_exposure_spearman"] < .3):
            row["flags"].append("weak_annual_stability")
        rows.append(row)
    selected_source = [name for name in names if name in candidates]
    phases = []
    for phase, positions in frame.groupby("season_type", sort=True).groups.items():
        values = cleaned.loc[positions, selected_source]
        phases.append(dict(phase=phase, profiles=len(positions),
                           raw_source_missing_fraction=float((~np.isfinite(raw_values.loc[positions, selected_source])).mean().mean()),
                           source_missing_fraction=float((~np.isfinite(values)).mean().mean()),
                           features_at_least_20_percent_missing=int((values.isna().mean() >= .2).sum())))
    sources = [data / "train_audit.parquet", data / "preprocessing.json", plan_path,
               raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", Path(__file__)]
    hashes = {}
    for path in sources:
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(status="complete", data_dir=str(data), raw_dir=str(raw),
        source_sha256=hashes, train_stints=len(assignments), training_unique_profiles=len(keys),
        unique_players=int(frame.player_id.nunique()), selected_features=len(names), source_features=len(selected_source),
        matches_saved_missing_counts=True, targets_read=False, dev_test_assignments_read=False,
        inputs_or_models_changed=False,
        screen_thresholds=dict(missing_fraction=.2, upper_total_attempts=20, low_attempt_fraction=.5,
                               minimum_attempt_observations=100, annual_spearman=.3, minimum_year_pairs=200,
                               minimum_minutes_each_year=500, per_game_rounding_allowance=.05),
        raw_missing_cells=sum(row["raw_missing"] for row in rows if row["feature"] in selected_source),
        cleaned_missing_cells=sum(row["missing"] for row in rows if row["feature"] in selected_source),
        added_by_30_minute_gate=sum(row["added_by_minutes"] for row in rows),
        other_cleanup_masks=sum(row["other_cleanup"] for row in rows),
        phase_summary=phases,
        flagged_counts={flag: sum(flag in row["flags"] for row in rows) for flag in
                        ("missing_at_least_20_percent", "mostly_under_20_attempts", "weak_annual_stability")},
        features=rows)
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "summary.json", report)
    _write(output / "missingness_by_season_phase.json", cohorts)
    (output / "FEATURE_REVIEW.md").write_text(_markdown(report))
    print(json.dumps({key: report[key] for key in ("status", "training_unique_profiles", "unique_players", "flagged_counts", "phase_summary")}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.data_dir, args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
