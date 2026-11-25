"""Build the six-season whole-game comparison from the existing local raw data.

The six architectures are unchanged. Full box-score rosters and every positive
source stint determine observed minutes/co-play. Incomplete games are recorded
and quarantined. All 507 columns remain, with audited profiles_v2 cleaning.
Each random split refits preprocessing on its unique training profiles only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline import features
from whole_game.data_engineering.prepare import validate_game_roster
from whole_game.data_engineering.coplay import build_game_overlap
from . import prepare as shared


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "project/data/raw_6seasons"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data_6seasons"
FEATURE_PLAN = ROOT / "project/data/feature_plan.json"
EXPECTED_SEASONS = [f"{year}-{str(year+1)[-2:]}" for year in range(2020, 2026)]
ORIGINAL_COUNTS = dict(train=2743, dev=582, test=589)


def split_counts(total):
    """Preserve the original experiment's approximate 70/15/15 proportions."""
    original = sum(ORIGINAL_COUNTS.values())
    train = round(total * ORIGINAL_COUNTS["train"] / original)
    dev = round(total * ORIGINAL_COUNTS["dev"] / original)
    counts = dict(train=train, dev=dev, test=total-train-dev)
    if min(counts.values()) < 1:
        raise ValueError("Need enough eligible games for all three partitions")
    return counts


def cleaned_profiles(slots, raw, plan):
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    metadata = shared._read(raw / "profiles/feature_manifest.json")["features"]
    keys = slots[shared.KEYS].drop_duplicates().sort_values(shared.KEYS).reset_index(drop=True)
    if source.duplicated(shared.KEYS).any():
        raise ValueError("Duplicate source player-season/phase profiles")
    matched = source.merge(keys, on=shared.KEYS, how="inner", validate="one_to_one")
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    clean = features.clean_profiles(matched, candidates, metadata, minimum_minutes=30.)
    index, requested = pd.MultiIndex.from_frame(matched[shared.KEYS]), pd.MultiIndex.from_frame(keys)
    aligned = clean.set_axis(index).reindex(requested)
    aligned["has_season_profile"] = (index.get_indexer(requested) >= 0).astype(float)
    aligned["season_stats_missing_fraction"] = aligned[candidates].isna().sum(axis=1) / len(candidates)
    binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == "has_season_profile"]
    quality = dict(cleaning_version=features.CLEANING_POLICY, selected_source_missing_cells=int(clean[[n for n in names if n in candidates]].isna().sum().sum()),
                   missing_requested_profiles=int((index.get_indexer(requested) < 0).sum()))
    return keys, aligned[names].to_numpy(np.float32), binary, quality


def load_six_seasons(raw_dir=DEFAULT_RAW):
    raw = Path(raw_dir).resolve()
    discovered = pd.read_parquet(raw / "stints/discovered_games.parquet")
    games = pd.read_parquet(raw / "boxscores/player_game_games.parquet")
    canonical = pd.read_parquet(raw / "stints/nba_games.parquet")
    players = pd.read_parquet(raw / "boxscores/player_game_stats.parquet")
    stints = pd.read_parquet(raw / "stints/nba_5v5_stints.parquet")
    for frame in (discovered, games, canonical, players, stints):
        frame["game_id"] = frame.game_id.astype(str)
    if (discovered.game_id.duplicated().any() or games.game_id.duplicated().any()
            or sorted(discovered.season.unique()) != EXPECTED_SEASONS):
        raise ValueError("Require one game record per ID and all six expected seasons")
    if canonical.game_id.duplicated().any():
        raise ValueError("Canonical PBP games must be unique")
    minutes = pd.to_numeric(players.minutes, errors="coerce")
    if not np.isfinite(minutes).all() or minutes.lt(0).any():
        raise ValueError("Source player minutes must be finite and nonnegative")
    dnp_rows = int(minutes.eq(0).sum())
    players = players.loc[minutes.gt(0)].copy()
    game_lookup = games.set_index("game_id", drop=False)
    canonical_lookup = canonical.set_index("game_id", drop=False)
    player_groups = {str(key): group for key, group in players.groupby("game_id", sort=False)}
    stint_groups = {str(key): group for key, group in stints.groupby("game_id", sort=False)}
    retained, roster_info, records = [], {}, []
    for _, discovery in discovered.sort_values(["game_date", "game_id"]).iterrows():
        game_id = discovery.game_id
        reasons, overlap, result = [], None, None
        if game_id not in game_lookup.index:
            reasons.append("missing_boxscore_game_metadata")
        else:
            game = game_lookup.loc[game_id].copy()
            for key in ("season", "season_type", "home_team_id", "away_team_id"):
                if str(game[key]) != str(discovery[key]):
                    reasons.append("discovery_boxscore_metadata_mismatch")
            if pd.Timestamp(game.game_date).normalize() != pd.Timestamp(discovery.game_date).normalize():
                reasons.append("discovery_boxscore_date_mismatch")
            if game_id not in canonical_lookup.index:
                reasons.append("missing_canonical_pbp_game")
            else:
                pbp = canonical_lookup.loc[game_id]
                for key in ("pbp_final_home", "pbp_final_away"):
                    if pd.notna(game[key]) and game[key] != pbp[key]:
                        reasons.append("boxscore_pbp_score_metadata_mismatch")
                    game[key] = pbp[key]
            result = validate_game_roster(player_groups.get(game_id, pd.DataFrame()), game)
            reasons.extend(result["reasons"])
            if result["eligible"] and not reasons:
                if result["score"] == 0:
                    reasons.append("nondecisive_final_score")
                else:
                    overlap = build_game_overlap(stint_groups.get(game_id, pd.DataFrame()),
                        result["home"].player_id, result["away"].player_id,
                        game_seconds=result["game_minutes"]*60,
                        home_minutes=result["home"].minutes, away_minutes=result["away"].minutes,
                        game_id=game_id, home_team_id=game.home_team_id, away_team_id=game.away_team_id)
                    reasons.extend(overlap["reasons"])
            if not reasons:
                row = game.to_dict()
                row.update({key: value for key, value in result.items() if key not in {"home", "away", "eligible", "reasons"}})
                row.update(split="cohort", source_split="six_season_cohort")
                retained.append(row)
                roster_info[game_id] = (result, overlap)
        records.append(dict(game_id=game_id, season=discovery.season, season_type=discovery.season_type,
                            eligible=not reasons, reasons=list(dict.fromkeys(reasons))))
    cohort = pd.DataFrame(retained).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if cohort.empty or sorted(cohort.season.unique()) != EXPECTED_SEASONS:
        raise ValueError("Whole-game validation must retain games from all six seasons")
    cohort["source_cohort_index"] = np.arange(len(cohort), dtype=np.int64)
    cohort["source_array_index"] = cohort.source_cohort_index
    maximum = max(len(result[side]) for result, overlap in roster_info.values() for side in ("home", "away"))
    unchanged = {side+"_weights": np.zeros((len(cohort), maximum), np.float32) for side in ("home", "away")}
    unchanged.update({name: np.zeros((len(cohort), maximum, maximum), np.float32)
                      for name in ("home_coplay", "away_coplay", "cross_coplay")})
    unchanged["score"] = cohort.score.to_numpy(np.float32)
    slot_rows = []
    for index, game in cohort.iterrows():
        result, overlap = roster_info[game.game_id]
        for side in ("home", "away"):
            roster = result[side]
            shares = (roster.minutes / roster.minutes.sum()).to_numpy(np.float32)
            unchanged[side+"_weights"][index, :len(roster)] = shares
            for slot, (_, player) in enumerate(roster.iterrows()):
                slot_rows.append(dict(game_id=game.game_id, season=game.season, season_type=game.season_type,
                    split="cohort", array_index=index, side=side, slot=slot, player_id=int(player.player_id),
                    player_name=player.get("player_name", ""), team_id=player.team_id,
                    minutes=float(player.minutes), minute_share=float(shares[slot])))
        for name in ("home_coplay", "away_coplay", "cross_coplay"):
            matrix = overlap[name]
            unchanged[name][index, :matrix.shape[0], :matrix.shape[1]] = matrix
    slots = pd.DataFrame(slot_rows)
    plan = shared._read(FEATURE_PLAN)
    keys, profile_values, binary, quality = cleaned_profiles(slots, raw, plan)
    manifest = dict(analysis_mode="retrospective_same_season_end", retrospective=True,
        feature_timing="same_season_final", forecasting_appropriate=False, sample_unit="game",
        actual_minutes_timing="observed_full_game", coplay_units="seconds", coplay_timing="observed_full_game",
        feature_names=plan["feature_names"], feature_count=len(plan["feature_names"]),
        source_feature_names=plan["source_feature_names"], missing_fraction_denominator=plan["missing_fraction_denominator"],
        cleaning_version=features.CLEANING_POLICY, seasons=EXPECTED_SEASONS,
        player_shape=[maximum, len(plan["feature_names"])],
        target="Final home points minus final away points, including overtime")
    files = [raw / name for name in ("stints/discovered_games.parquet", "boxscores/player_game_games.parquet",
        "boxscores/player_game_stats.parquet", "stints/nba_games.parquet", "stints/nba_5v5_stints.parquet", "profiles/profiles.parquet", "profiles/feature_manifest.json")]
    files += [FEATURE_PLAN, Path(__file__), Path(features.__file__)]
    coverage = dict(discovered_games=len(discovered), eligible_games=len(cohort),
        quarantined_games=len(discovered)-len(cohort), seasons=EXPECTED_SEASONS, zero_minute_dnp_rows_ignored=dnp_rows,
        season_game_counts=cohort.groupby("season").size().to_dict(), max_players=maximum,
        reasons=dict(Counter(reason for row in records for reason in row["reasons"])),
        exclusions=[row for row in records if not row["eligible"]],
        all_positive_duration_stints_used=True, short_stints_and_garbage_time_retained=True,
        cleaning_version=features.CLEANING_POLICY,
        comparison_note="Six-season run uses audited profiles_v2 source cleaning; old three-season results used legacy descriptors.")
    return dict(games=cohort, slots=slots, keys=keys, raw=profile_values, names=plan["feature_names"], binary=binary,
                quality=quality, unchanged=unchanged, counts=split_counts(len(cohort)), manifest=manifest,
                source_dir=raw, source_sha256={str(path): shared._hash(path) for path in files}, coverage=coverage)


def prepare_all(output_dir=DEFAULT_OUTPUT, seeds=(42, 43, 44), raw_dir=DEFAULT_RAW):
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Use a fresh six-season data directory")
    bundle = load_six_seasons(raw_dir)
    output.mkdir(parents=True, exist_ok=False)
    shared._write(output / "six_season_coverage.json", bundle["coverage"])
    results = [shared.prepare_seed(bundle, output / f"seed_{seed}", seed) for seed in seeds]
    for path, expected in bundle["source_sha256"].items():
        if shared._hash(path) != expected:
            raise ValueError(f"Raw source changed during preparation: {path}")
    print({"coverage": bundle["coverage"] | {"exclusions": "see six_season_coverage.json"}, "splits": results}, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prepare_all(**vars(args))


if __name__ == "__main__":
    main()
