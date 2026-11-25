"""Estimate a five-minute margin conditional on a supplied rotation plan.

The caller provides each actual or planned 5-vs-5 matchup and its duration.
This interface does not predict future rotations and is not an unconditional
pre-window forecast. Only the starting score/clock and prior-season player
profiles enter the shared matchup models; intermediate scores are not inputs.
"""
from __future__ import annotations

import argparse
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from experiments.stints_five_minute_windows.predict import build_inputs as build_matchup_inputs


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = EXPERIMENT / "data/seed_42"
TARGET = "home-minus-away five-minute points conditional on observed on-court lineups and durations"
REQUIRED_SEGMENT_KEYS = {"home_players", "away_players", "duration_seconds"}


def _schedule(schedule):
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError("Provide a nonempty list of rotation segments")
    durations = []
    for segment in schedule:
        if not isinstance(segment, dict) or set(segment) != REQUIRED_SEGMENT_KEYS:
            raise ValueError("Each segment must contain only home_players, away_players and duration_seconds")
        duration = segment["duration_seconds"]
        if (isinstance(duration, bool) or not isinstance(duration, Real)
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError("Every duration_seconds must be positive and finite")
        durations.append(float(duration))
    if not math.isclose(math.fsum(durations), 300., rel_tol=0., abs_tol=1e-6):
        raise ValueError("Rotation durations must sum to exactly 300 seconds")
    return durations


def build_inputs(prepared_data_dir, raw_dir, season, schedule, home_score,
                 away_score, elapsed_minutes):
    """Build inspectable tensors using the saved training normalizer.

    Each supplied matchup receives the identical window-start score and clock.
    Its duration affects only the integration weight. Individual missing prior
    profiles retain the same presence flag and imputation as training.
    """
    durations = _schedule(schedule)
    tensors, metadata = [], []
    for segment in schedule:
        inputs, details = build_matchup_inputs(prepared_data_dir, raw_dir, season,
            segment["home_players"], segment["away_players"], home_score,
            away_score, elapsed_minutes)
        tensors.append(inputs)
        metadata.append(dict(home_players=details["home_players"], away_players=details["away_players"],
                             duration_seconds=float(segment["duration_seconds"]),
                             home_has_previous_profile=details["home_has_previous_profile"],
                             away_has_previous_profile=details["away_has_previous_profile"],
                             missing_previous_profile_ids=details["missing_previous_profile_ids"]))
    values = dict(home=np.stack([value["home"][0] for value in tensors])[None],
                  away=np.stack([value["away"][0] for value in tensors])[None],
                  duration_weights=np.array([durations], np.float32)/300.,
                  context=tensors[0]["context"])
    summary = {key: details[key] for key in (
        "target_season", "profile_season", "profile_season_type", "feature_count",
        "home_score", "away_score", "elapsed_minutes", "horizon_minutes", "end_minutes",
        "preprocessing", "prepared_data_dir", "raw_dir")}
    summary.update(schedule=metadata, total_duration_seconds=float(math.fsum(durations)),
                   rotation_input="Caller-provided planned or observed matchups and durations",
                   interpretation="Requires a provided rotation plan; not an unconditional pre-window forecast.")
    return values, summary


def predict_window(checkpoint, prepared_data_dir, raw_dir, season, schedule,
                   home_score, away_score, elapsed_minutes):
    """Return an expected point margin conditional on the supplied rotation.

    For an upcoming interval the schedule must be planned or separately
    predicted. Supplying realized rotations evaluates conditional performance
    after observing who actually played; the model does not infer that plan.
    """
    checkpoint = Path(checkpoint).resolve()
    values, details = build_inputs(prepared_data_dir, raw_dir, season, schedule,
                                  home_score, away_score, elapsed_minutes)
    config_path = checkpoint.parent / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if config.get("target") != TARGET:
            raise ValueError("Checkpoint metadata must describe the observed-lineup five-minute model")
        if config.get("data_dir") and Path(config["data_dir"]).resolve() != Path(prepared_data_dir).resolve():
            raise ValueError("Use the prepared data directory recorded in the checkpoint config.json")
    from .model import load_model
    network = load_model(checkpoint)
    wanted = {tensor.name.split(":")[0] for tensor in network.inputs}
    if not {"home", "away", "duration_weights"} <= wanted or not wanted <= set(values):
        raise ValueError("Checkpoint must accept actual-matchup segments and duration weights")
    for tensor in network.inputs:
        name = tensor.name.split(":")[0]
        shape = tuple(tensor.shape[1:])
        actual = tuple(values[name].shape[1:])
        if len(shape) != len(actual) or any(expected is not None and expected != found
                                            for expected, found in zip(shape, actual)):
            raise ValueError(f"Checkpoint {name} shape disagrees with the supplied rotation and saved features")
    prediction = np.asarray(network({key: values[key] for key in wanted}, training=False)).reshape(-1)
    if prediction.shape != (1,) or not np.isfinite(prediction).all():
        raise ValueError("Checkpoint must produce one finite five-minute point margin")
    margin = float(prediction[0])
    return dict(**details, checkpoint=str(checkpoint),
                expected_home_minus_away_points_next_five_minutes=margin,
                expected_home_minus_away_points_per_minute=margin/5.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--schedule-json", type=Path, required=True,
                        help="JSON list of home_players, away_players and duration_seconds for each matchup")
    parser.add_argument("--season", required=True)
    parser.add_argument("--home-score", type=int, required=True)
    parser.add_argument("--away-score", type=int, required=True)
    parser.add_argument("--elapsed-minutes", type=float, required=True)
    args = parser.parse_args()
    result = predict_window(args.checkpoint, args.data_dir, args.raw_dir, args.season,
                            json.loads(args.schedule_json.read_text()), args.home_score,
                            args.away_score, args.elapsed_minutes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
