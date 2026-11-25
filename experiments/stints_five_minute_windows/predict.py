"""Forecast the next five minutes from supplied current lineups and score.

Only player profiles from the preceding regular season are read. The saved
training preprocessing is applied without refitting. Future substitutions,
minutes, co-play, and outcomes are neither required nor read.
"""
from __future__ import annotations

import argparse
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re

import numpy as np
import pandas as pd

from project.data_pipeline.features import CLEANING_POLICY, clean_profiles, transform


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
DEFAULT_DATA_DIR = EXPERIMENT / "data/seed_42"
DEFAULT_RAW_DIR = ROOT / "project/data/raw_6seasons"
KEYS = ["season", "season_type", "player_id"]
TARGET = "home-minus-away points over the next five game-clock minutes"


def _read(path):
    return json.loads(Path(path).read_text())


def _previous_season(season):
    match = re.fullmatch(r"(\d{4})-(\d{2})", str(season))
    if match is None or match[2] != str(int(match[1]) + 1)[-2:]:
        raise ValueError("Season must be a consecutive NBA season such as '2026-27'")
    year = int(match[1])
    return f"{year-1}-{str(year)[-2:]}"


def _players(values, side):
    values = list(values)
    if len(values) != 5 or any(isinstance(player, bool) or not isinstance(player, Integral)
                               or player <= 0 for player in values):
        raise ValueError(f"{side} must contain five positive integer player IDs")
    return [int(player) for player in values]


def _score(value, side):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{side} score must be a nonnegative integer")
    return int(value)


def _raw_directory(prepared, raw_dir):
    if raw_dir is not None:
        return Path(raw_dir).resolve()
    report = prepared / "build_report.json"
    if report.exists() and _read(report).get("raw_dir"):
        return Path(_read(report)["raw_dir"]).resolve()
    return DEFAULT_RAW_DIR


def build_inputs(prepared_data_dir, raw_dir, season, home_players, away_players,
                 home_score, away_score, elapsed_minutes):
    """Return model tensors and provenance for one supplied game state.

    A player without a prior profile is retained and gets the same presence
    flag and saved-training imputation used in preparation. Absence of the
    entire preceding regular season is an error, rather than silently
    replacing every player with an imputed profile.
    """
    prior = _previous_season(season)
    home, away = _players(home_players, "home"), _players(away_players, "away")
    players = home + away
    if len(set(players)) != 10:
        raise ValueError("The two lineups must contain ten distinct players")
    home_score, away_score = _score(home_score, "home"), _score(away_score, "away")
    if (isinstance(elapsed_minutes, bool) or not isinstance(elapsed_minutes, Real)
            or not math.isfinite(elapsed_minutes) or not 0 <= elapsed_minutes <= 43):
        raise ValueError("Elapsed game-clock minutes must be between 0 and 43 for a complete five-minute regulation forecast")

    prepared = Path(prepared_data_dir).resolve()
    raw = _raw_directory(prepared, raw_dir)
    manifest, state = _read(prepared / "feature_manifest.json"), _read(prepared / "preprocessing.json")
    names = manifest["feature_names"]
    candidates = manifest["source_feature_names"]
    if (not names or len(names) != len(set(names))
            or names != state.get("feature_names")
            or manifest.get("feature_count", len(names)) != len(names)):
        raise ValueError("Saved feature manifest and training preprocessing must have the same exact column order")
    if manifest.get("feature_timing") != "previous_season_regular_season_final":
        raise ValueError("Use prepared five-minute data with previous-season regular-season profiles")
    if manifest.get("cleaning_version", CLEANING_POLICY) != CLEANING_POLICY:
        raise ValueError("Saved data use a different player-profile cleaning policy")
    if (not candidates or len(candidates) != len(set(candidates)) or
            manifest.get("missing_fraction_denominator") != len(candidates)):
        raise ValueError("Saved source-feature list and missing-fraction denominator disagree")

    source_manifest = _read(raw / "profiles/feature_manifest.json")
    if source_manifest.get("feature_timing") != "same_season_final":
        raise ValueError("Raw player profiles must be explicitly season-final; the requested season is lagged here")
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    if not set(KEYS + candidates) <= set(source):
        raise ValueError("Raw player profiles lack required identity or source-feature columns")
    source["player_id"] = source.player_id.astype(np.int64)
    if source.duplicated(KEYS).any():
        raise ValueError("Duplicate season/phase/player profiles")
    previous = source.loc[source.season.eq(prior) & source.season_type.eq("Regular Season")]
    if previous.empty:
        raise ValueError(f"No Regular Season profiles are available for {prior}, required to predict target season {season}")
    matched = previous.loc[previous.player_id.isin(players)]
    cleaned = clean_profiles(matched, candidates, source_manifest["features"], minimum_minutes=30.)
    frame = cleaned.set_axis(matched.player_id.to_numpy()).reindex(players)
    present = np.isin(players, matched.player_id.to_numpy())
    frame["season_stats_missing_fraction"] = frame.isna().sum(axis=1).to_numpy(float) / len(candidates)
    frame["has_season_profile"] = present.astype(float)
    if not set(names) <= set(frame):
        raise ValueError("Selected model features cannot be constructed from the raw player profiles")
    # Preparation quantizes cleaned observations to float32 before applying the
    # saved float64 preprocessing arithmetic; use that identical path here.
    normalized = transform(frame[names].to_numpy(np.float32), state)
    inputs = dict(home=normalized[None, :5], away=normalized[None, 5:],
                  context=np.array([[(home_score-away_score)/20., float(elapsed_minutes)/48.]], np.float32))
    details = dict(target_season=str(season), profile_season=prior,
                   profile_season_type="Regular Season", feature_count=len(names),
                   home_players=home, away_players=away,
                   home_has_previous_profile=present[:5].tolist(),
                   away_has_previous_profile=present[5:].tolist(),
                   missing_previous_profile_ids=[player for player, available in zip(players, present) if not available],
                   home_score=home_score, away_score=away_score,
                   elapsed_minutes=float(elapsed_minutes), horizon_minutes=5.,
                   end_minutes=float(elapsed_minutes)+5.,
                   preprocessing="Saved training clipping, imputation and scaling; no refit",
                   prepared_data_dir=str(prepared), raw_dir=str(raw))
    return inputs, details


def predict_window(checkpoint, prepared_data_dir, raw_dir, season, home_players,
                   away_players, home_score, away_score, elapsed_minutes):
    """Predict a five-minute point margin, not a win probability.

    This forecast is conditional on the supplied current five-player lineups.
    Subsequent substitutions are unobserved; the model learned their typical
    consequences from historical window outcomes.
    """
    checkpoint = Path(checkpoint).resolve()
    inputs, details = build_inputs(prepared_data_dir, raw_dir, season, home_players,
                                   away_players, home_score, away_score, elapsed_minutes)
    config_path = checkpoint.parent / "config.json"
    if config_path.exists():
        config = _read(config_path)
        if config.get("target") != TARGET:
            raise ValueError("Checkpoint metadata do not describe a five-minute point-margin model")
        if config.get("data_dir") and Path(config["data_dir"]).resolve() != Path(prepared_data_dir).resolve():
            raise ValueError("Use the prepared data directory recorded in this checkpoint's config.json")
    from .model import load_model
    network = load_model(checkpoint)
    wanted = {tensor.name.split(":")[0] for tensor in network.inputs}
    if not {"home", "away"} <= wanted or not wanted <= set(inputs):
        raise ValueError("Checkpoint must accept the two starting lineups and optional starting context")
    for tensor in network.inputs:
        name = tensor.name.split(":")[0]
        if tuple(tensor.shape[1:]) != tuple(inputs[name].shape[1:]):
            raise ValueError(f"Checkpoint {name} shape disagrees with the saved feature table")
    output = np.asarray(network({name: inputs[name] for name in wanted}, training=False)).reshape(-1)
    if output.shape != (1,) or not np.isfinite(output).all():
        raise ValueError("Checkpoint must return one finite predicted point margin")
    margin = float(output[0])
    return dict(**details, checkpoint=str(checkpoint),
                expected_home_minus_away_points_next_five_minutes=margin,
                expected_home_minus_away_points_per_minute=margin/5.,
                interpretation="Regression forecast from supplied current lineups; future substitutions are unobserved. This is not a win probability.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, help="Defaults to the preparation metadata, then the local six-season raw collection")
    parser.add_argument("--season", required=True, help="Target season, e.g. 2026-27")
    parser.add_argument("--home-players", nargs=5, type=int, required=True, metavar="ID")
    parser.add_argument("--away-players", nargs=5, type=int, required=True, metavar="ID")
    parser.add_argument("--home-score", type=int, required=True)
    parser.add_argument("--away-score", type=int, required=True)
    parser.add_argument("--elapsed-minutes", type=float, required=True, help="Elapsed regulation game-clock minutes, from 0 through 43")
    args = parser.parse_args()
    result = predict_window(args.checkpoint, args.data_dir, args.raw_dir, args.season,
                            args.home_players, args.away_players, args.home_score,
                            args.away_score, args.elapsed_minutes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
