"""Fit expanding-window ridge margins and calibrate probabilities on earlier games."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models import ridge
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT


ROOT = ASOF_ROOT.with_name("opening_forward_ridge")
FINAL_DATA_ROOT = ASOF_ROOT.with_name("opening_final")
FINAL_RUN_ROOT = ROOT.with_name("opening_final_forward_ridge")
WARMUP_SEASON = "2017-18"
INNER_BLOCKS = 5


def training_windows(games, *, warmup_season=WARMUP_SEASON):
    """Split the warm-up in half, then split later games into five blocks, retaining whole dates."""
    dates = games.game_date.to_numpy()
    rows = games.row.to_numpy()
    np.testing.assert_array_equal(rows, np.arange(len(games)))
    if not games.game_date.is_monotonic_increasing or games.game_id.duplicated().any():
        raise ValueError("Training rows must be unique games ordered chronologically")
    warmup = games.season.eq(warmup_season).to_numpy()
    warmup_end = int(warmup.sum())
    if not warmup_end or warmup_end == len(games) or not warmup[:warmup_end].all():
        raise ValueError("The warm-up season must comprise the initial training rows")
    seed_end = int(dates.searchsorted(dates[(warmup_end - 1) // 2], side="right"))
    remaining = len(games) - warmup_end
    ends = [seed_end, warmup_end]
    for block in range(1, INNER_BLOCKS + 1):
        target = warmup_end + (remaining * block + INNER_BLOCKS - 1) // INNER_BLOCKS
        ends.append(int(dates.searchsorted(dates[target - 1], side="right")))
    if any(a >= b or dates[a - 1] >= dates[a] for a, b in zip(ends, ends[1:])):
        raise ValueError("Expected nonempty, date-disjoint training and score windows")
    return list(zip(ends, ends[1:]))


def period(games, begin, end):
    return {
        "count": end - begin, "first_date": str(games.game_date.iloc[begin]),
        "last_date": str(games.game_date.iloc[end - 1]),
    }


def fit(season, *, data_root=ASOF_ROOT, run_root=ROOT, warmup_season=WARMUP_SEASON):
    from .forward_ridge_features import ForwardRidgeFeatures

    data = data_root / season / "data"
    folder = run_root / season
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "ridge"
    manifest = json.loads((data / "manifest.json").read_text())
    settings = {
        "season": season, "method": "expanding margin fits with earlier forward-margin calibration",
        "warmup_season": warmup_season, "inner_blocks": INNER_BLOCKS, "penalty": ridge.RIDGE_PENALTY,
        "data_manifest_sha256": sha256((data / "manifest.json").read_bytes()).hexdigest(),
    }
    with (folder / ".ridge.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            previous = json.loads((target / "result.json").read_text())
            outputs = ("model.keras", "offsets.parquet", "warmup_calibration.parquet")
            if any(previous.get(k) != v for k, v in settings.items()) or not all(
                    (target / name).is_file() for name in outputs):
                raise ValueError(f"Existing chronological fit differs at {target}")
            return

        features = ForwardRidgeFeatures(data)
        games = features.games.reset_index(drop=True)
        windows = training_windows(games, warmup_season=warmup_season)
        margins = (games.home_points - games.away_points).to_numpy(dtype=np.float64)
        truth = margins > 0
        if (margins == 0).any() or not np.isfinite(margins).all():
            raise ValueError("Expected a non-tied score for every training game")
        with np.load(data / "train.npz", allow_pickle=False) as training:
            np.testing.assert_array_equal(games.game_id, training["game_id"])
            np.testing.assert_array_equal(margins, training["margin"])
            np.testing.assert_array_equal(truth, training["home_win"])

        forward_margin = np.full(len(games), np.nan)
        seed_end = windows[0][0]
        blocks, offsets = [], []
        for number, (fit_end, score_end) in enumerate(windows):
            design = features.design(fit_end, score_end)
            coefficients, intercept = ridge.fit_ridge(design[:fit_end], margins[:fit_end])
            output = design[fit_end:score_end] @ coefficients + intercept
            if not np.isfinite(output).all():
                raise ValueError(f"Nonfinite ridge predictions in {season} block {number}")
            scored = games.iloc[fit_end:score_end][["row", "game_id", "game_date"]].copy()
            scored = scored.assign(home_win=truth[fit_end:score_end], actual_margin=margins[fit_end:score_end],
                                   ridge_margin=output, block=number)
            block = {
                "block": number, "margin_training": period(games, 0, fit_end),
                "scored": period(games, fit_end, score_end),
                "prefix_scaler_sha256": features.last_scaler_digest,
                "prefix_training_profiles": int(features.last_profile_count),
            }
            if number == 0:
                warmup_predictions = scored
            else:
                scale = ridge.fit_probability_scale(forward_margin[seed_end:fit_end], truth[seed_end:fit_end])
                block.update(calibration=period(games, seed_end, fit_end), scale=scale)
                offsets.append(scored.assign(ridge_scale=scale, ridge_offset=scale * output))
            blocks.append(block)
            forward_margin[fit_end:score_end] = output

        all_rows = len(games)
        # The final model is deployed with the outer training partition's archived feature transform.
        final_design = features.verify_full_design()
        if features.last_scaler_digest != manifest["preprocessing_sha256"]:
            raise ValueError("Final transform differs from the archived training transform")
        coefficients, intercept = ridge.fit_ridge(final_design, margins)
        scale = ridge.fit_probability_scale(forward_margin[seed_end:], truth[seed_end:])
        exported = ridge.build_ridge(manifest["roster_width"], coefficients, intercept, scale)
        final = {
            "margin_training": period(games, 0, all_rows), "calibration": period(games, seed_end, all_rows),
            "scale": scale, "prefix_scaler_sha256": features.last_scaler_digest,
        }
        all_offsets = pd.concat(offsets, ignore_index=True)
        np.testing.assert_array_equal(all_offsets.row, np.arange(windows[0][1], all_rows))
        with TemporaryDirectory(dir=folder, prefix=".ridge-") as tmp:
            work = Path(tmp) / "ridge"
            work.mkdir()
            exported.save(work / "model.keras")
            restored = keras.saving.load_model(work / "model.keras", compile=False)
            for actual, expected in zip(restored.get_weights(), exported.get_weights(), strict=True):
                np.testing.assert_array_equal(actual, expected)
            warmup_predictions.to_parquet(work / "warmup_calibration.parquet", index=False)
            all_offsets.to_parquet(work / "offsets.parquet", index=False)
            result = {**settings, "blocks": blocks, "final_fit": final, "hybrid_training_games": len(all_offsets)}
            (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            work.rename(target)
        print(f"{season}: {len(all_offsets)} sequential ridge offsets; final scale {scale:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=FOLDS)
    parser.add_argument("--season-final", action="store_true", help="Use same-season final snapshots on completed folds")
    args = parser.parse_args()
    if args.season_final and args.season == FOLDS[-1]:
        parser.error("The current season's final player profiles are unavailable")
    seasons = FOLDS[:-1] if args.season_final else FOLDS
    roots = {"data_root": FINAL_DATA_ROOT, "run_root": FINAL_RUN_ROOT} if args.season_final else {}
    for season in ([args.season] if args.season else seasons):
        fit(season, **roots)
