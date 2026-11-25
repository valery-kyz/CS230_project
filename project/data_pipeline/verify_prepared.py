"""Verify prepared NBA datasets without training or evaluating a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import KEYS, ROOT, SIDES, SPLITS, profile_vectors, read_games, roster, select_stints


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def _same_numeric(actual, expected, message):
    a, b = np.asarray(actual), np.asarray(expected)
    _require(a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=False), message)


def _profile_keys(rows, model, rosters):
    keys = set()
    for row in rows.itertuples(index=False):
        for side in SIDES:
            players = (rosters[str(row.game_id)][side].player_id if model == "whole_game" else
                       [getattr(row, f"{side}_player_{j}_id") for j in range(1, 6)])
            keys.update((row.season, row.season_type, int(player)) for player in players)
    return keys


def verify_prepared(data_dir: Path, model: str, seasons: list[str], raw_dir: Path | None = None) -> dict:
    """Check all partitions; with raw_dir also reconstruct training preprocessing and inputs.

    This reads test tensors solely for integrity checks, never model selection or metrics.
    """
    directory = Path(data_dir).resolve()
    _require(model in {"whole_game", "stints"}, "Unknown model; use whole_game or stints")
    _require(bool(seasons) and len(seasons) == len(set(seasons)), "Provide distinct expected seasons")
    manifest = _json(directory / "feature_manifest.json")
    state = _json(directory / "preprocessing.json")
    summary = _json(directory / "summary.json")
    stint_policy = summary.get("stint_policy", "filtered")
    _require(stint_policy in ("all", "filtered"), "Unknown stint retention policy")
    keep_all = model == "stints" and stint_policy == "all"
    plan = _json(ROOT / "data/feature_plan.json")
    settings = summary["splits"]
    names = manifest["feature_names"]
    _require(names == plan["feature_names"] and len(names) == 507,
             "Prepared feature order differs from the project's 507-feature plan")
    _require(manifest.get("feature_count") == len(names) and state["feature_names"] == names,
             "Feature manifest, preprocessing, and feature count disagree")
    _require(manifest.get("feature_timing") == "same_season_final", "Missing retrospective feature timing")
    _require(summary.get("model") == model, "Summary model differs from requested model")
    _require(state.get("fit_scope") == "Unique exact training season/phase/player keys only; no roster padding.",
             "Preprocessing does not declare the expected train-only fitting scope")
    fit_count = state.get("training_unique_profiles")
    _require(isinstance(fit_count, int) and fit_count > 0 and summary.get("training_unique_profiles") == fit_count,
             "Training-profile counts disagree or are invalid")
    for key in ("impute_values", "centers", "scales", "observed_counts", "missing_counts"):
        values = np.asarray(state[key], dtype=float)
        _require(values.shape == (len(names),) and np.isfinite(values).all(), f"Invalid preprocessing {key}")
    _require(np.all(np.asarray(state["scales"]) > 0), "Preprocessing scales must be positive")
    observed, missing = np.asarray(state["observed_counts"]), np.asarray(state["missing_counts"])
    _require(np.all(observed >= 0) and np.all(missing >= 0)
             and np.all(observed == np.floor(observed)) and np.all(missing == np.floor(missing))
             and np.all(observed + missing == fit_count), "Preprocessing observation counts disagree with training profiles")

    audits, seen_games, seen_seasons, previous_date = {}, set(), set(), None
    for split in SPLITS:
        audit = pd.read_parquet(directory / f"{split}_audit.parquet")
        needed = {"game_id", "game_date", "season", "season_type", "split", "array_index"}
        _require(needed <= set(audit), f"{split}: audit is missing required columns")
        _require(len(audit) > 0 and not audit[list(needed)].isna().any().any(), f"{split}: empty audit or null keys")
        audit["game_id"] = audit.game_id.astype(str)
        dates = pd.to_datetime(audit.game_date, errors="raise").dt.normalize()
        _require(not dates.isna().any() and dates.is_monotonic_increasing, f"{split}: invalid or unsorted dates")
        _require(previous_date is None or dates.min() > previous_date, f"{split}: splits share dates or are not chronological")
        previous_date = dates.max()
        games = set(audit.game_id)
        _require(not games & seen_games, f"{split}: game leakage across partitions")
        seen_games |= games
        seen_seasons |= set(audit.season)
        _require(audit.split.eq(split).all(), f"{split}: incorrect audit split labels")
        _require(audit.season_type.isin(["Regular Season", "Playoffs"]).all(), f"{split}: unknown season phase")
        _require(np.array_equal(audit.array_index.to_numpy(), np.arange(len(audit))), f"{split}: array_index is misaligned")
        expected_split = np.where(dates <= pd.Timestamp(settings["train_end"]), "train",
                                  np.where(dates <= pd.Timestamp(settings["dev_end"]), "dev", "test"))
        _require(np.all(expected_split == split), f"{split}: dates disagree with frozen chronological boundaries")
        key = ["game_id"] if model == "whole_game" else ["game_id", "stint_id"]
        _require(set(key) <= set(audit) and not audit.duplicated(key).any(), f"{split}: duplicate example keys")
        counts = {"examples": len(audit), "games": len(games)}
        _require(summary["counts"][split] == counts, f"{split}: summary counts disagree with audit")
        audits[split] = audit
    _require(seen_seasons == set(seasons), f"Expected seasons {sorted(seasons)}, found {sorted(seen_seasons)}")

    vectors, rosters, raw_checks = None, {}, False
    if raw_dir is not None:
        raw = Path(raw_dir).resolve()
        games = read_games(raw, settings)
        if model == "whole_game":
            players = pd.read_parquet(raw / "boxscores/player_game_stats.parquet")
            players["game_id"] = players.game_id.astype(str)
            players = players.loc[pd.to_numeric(players.minutes, errors="coerce") > 0]
            grouped = {str(key): value for key, value in players.groupby("game_id", sort=False)}
            for _, game in games.iterrows():
                teams = roster(grouped.get(game.game_id, pd.DataFrame()), game)
                if teams is not None and game.game_id not in settings.get("whole_game_exclusions", {}) and game.pbp_final_home != game.pbp_final_away:
                    rosters[str(game.game_id)] = teams
            selected = games.loc[games.game_id.isin(rosters)].copy()
        else:
            selected = select_stints(raw, games, summary.get("min_stint_seconds", 60.), keep_all=keep_all)
            if keep_all:
                _require(summary.get("source_stints") == len(selected)
                         and summary.get("retained_stints") == len(selected)
                         and summary.get("excluded_stints") == 0, "All-stint preparation dropped source rows")
        canonical_columns = ["game_id", "season", "season_type", "game_date"]
        if model == "stints":
            canonical_columns += ["stint_id", "start_tenths", "end_tenths", "home_points", "away_points",
                                  "start_home_points", "start_away_points", "start_period", "start_seconds_remaining",
                                  "duration_seconds", *[f"{side}_player_{i}_id" for side in SIDES for i in range(1, 6)]]
            if keep_all:
                canonical_columns += ["garbage_time", "starters_on_court"]
        else:
            canonical_columns += ["home_team_id", "away_team_id", "pbp_final_home", "pbp_final_away"]
        for split, audit in audits.items():
            source = selected.loc[selected.split.eq(split)].reset_index(drop=True)
            _require(len(source) == len(audit), f"{split}: prepared/raw eligible example counts differ")
            for column in canonical_columns:
                if column == "game_date":
                    equal = np.array_equal(pd.to_datetime(source[column]).to_numpy(), pd.to_datetime(audit[column]).to_numpy())
                elif column in {"game_id", "stint_id", "season", "season_type", "home_team_id", "away_team_id"}:
                    equal = np.array_equal(source[column].astype(str).to_numpy(), audit[column].astype(str).to_numpy())
                else:
                    equal = np.allclose(source[column].to_numpy(float), audit[column].to_numpy(float), rtol=0, atol=1e-6)
                _require(equal, f"{split}: prepared audit {column} differs from raw eligible examples")
        all_rows = pd.concat(audits.values(), ignore_index=True)
        requests = _profile_keys(all_rows, model, rosters)
        train_keys = _profile_keys(audits["train"], model, rosters)
        _require(len(train_keys) == fit_count, "Unique raw training-profile count differs from fitted preprocessing")
        vectors, rebuilt_state = profile_vectors(raw, requests, train_keys, plan)
        _require(set(rebuilt_state) == set(state), "Saved/rebuilt preprocessing fields differ")
        for key, value in rebuilt_state.items():
            if isinstance(value, list) and value and isinstance(value[0], (int, float)):
                _same_numeric(state[key], value, f"Preprocessing {key} does not match a fresh train-only fit")
            elif isinstance(value, dict) and key == "clipping_bounds":
                _require(set(state[key]) == set(value), "Preprocessing clipping fields differ")
                for feature, bounds in value.items():
                    _same_numeric(state[key][feature], bounds, f"Clipping bounds differ for {feature}")
            else:
                _require(state[key] == value, f"Preprocessing {key} does not match a fresh train-only fit")
        raw_checks = True
    elif model == "stints":
        train_keys = _profile_keys(audits["train"], model, {})
        _require(len(train_keys) == fit_count, "Unique training lineup profiles disagree with preprocessing count")

    counts = {}
    for split, audit in audits.items():
        with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        expected_fields = ({"home", "away", "home_weights", "away_weights", "score"} if model == "whole_game" else
                           {"home", "away", "context", "margin", "target", "duration_seconds"})
        _require(set(arrays) == expected_fields, f"{split}: unexpected NPZ fields")
        _require(all(value.dtype == np.float32 and np.isfinite(value).all() for value in arrays.values()),
                 f"{split}: every tensor must contain finite float32 values")
        home, away = arrays["home"], arrays["away"]
        _require(home.ndim == 3 and home.shape == away.shape and home.shape[0] == len(audit)
                 and home.shape[2] == len(names), f"{split}: feature tensor shapes disagree with audit/manifest")
        target = arrays["score" if model == "whole_game" else "margin"]
        _require(target.shape == (len(audit),) and (keep_all or np.all(target != 0)), f"{split}: invalid or tied target margins")
        if model == "whole_game":
            _same_numeric(target, audit.pbp_final_home.to_numpy(float) - audit.pbp_final_away.to_numpy(float),
                          f"{split}: game targets disagree with final scores")
            for side in SIDES:
                weights = arrays[f"{side}_weights"]
                _require(weights.shape == home.shape[:2] and np.all(weights >= 0), f"{split}: invalid {side} weights")
                _same_numeric(weights.sum(axis=1), np.ones(len(audit)), f"{split}: {side} weights do not sum to one")
                _require(np.all(np.count_nonzero(weights, axis=1) >= 5), f"{split}: a team has fewer than five active players")
                _require(np.all(arrays[side][weights == 0] == 0), f"{split}: nonzero padded player features")
                active = weights > 0
                _require(not np.any((~active[:, :-1]) & active[:, 1:]), f"{split}: active players appear after padding")
        else:
            _require(home.shape[1] == 5 and arrays["context"].shape == (len(audit), 2), f"{split}: invalid stint input shapes")
            for key in ("target", "duration_seconds"):
                _require(arrays[key].shape == (len(audit),), f"{split}: invalid {key} shape")
            _same_numeric(target, audit.home_points.to_numpy(float) - audit.away_points.to_numpy(float), f"{split}: stint margins disagree")
            expected_target = np.where(target > 0, 1., np.where(target < 0, 0., .5))
            _same_numeric(arrays["target"], expected_target, f"{split}: incorrect win/draw/loss targets")
            _same_numeric(arrays["duration_seconds"], audit.duration_seconds.to_numpy(float), f"{split}: duration tensors disagree")
            _require(np.all(arrays["duration_seconds"] > 0), f"{split}: invalid nonpositive stint duration")
            if not keep_all:
                _require(np.all(arrays["duration_seconds"] >= summary.get("min_stint_seconds", 60.)), f"{split}: short stints retained")
            _same_numeric(audit.duration_seconds, (audit.end_tenths - audit.start_tenths) / 10., f"{split}: stint times/duration disagree")
            context = np.column_stack(((audit.start_home_points - audit.start_away_points) / 20., audit.start_tenths / 600. / 48.))
            _same_numeric(arrays["context"], context, f"{split}: starting-context tensors disagree with audit")
            if not keep_all:
                _require(not audit.garbage_time.fillna(True).astype(bool).any(), f"{split}: garbage-time stint retained")
            ids = audit[[f"{side}_player_{j}_id" for side in SIDES for j in range(1, 6)]].to_numpy(float)
            _require(np.isfinite(ids).all() and np.all(ids > 0) and np.all(ids == np.floor(ids))
                     and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), f"{split}: invalid or repeated lineup players")
        if vectors is not None:
            for index, row in enumerate(audit.itertuples(index=False)):
                for side in SIDES:
                    players = (rosters[str(row.game_id)][side].player_id.tolist() if model == "whole_game" else
                               [getattr(row, f"{side}_player_{j}_id") for j in range(1, 6)])
                    expected = np.asarray([vectors[(row.season, row.season_type, int(player))] for player in players])
                    _same_numeric(arrays[side][index, :len(players)], expected, f"{split}: {side} player features differ at row {index}")
                    if model == "whole_game":
                        minutes = rosters[str(row.game_id)][side].minutes.to_numpy(float)
                        _same_numeric(arrays[f"{side}_weights"][index, :len(players)], minutes / minutes.sum(),
                                      f"{split}: {side} minute weights differ at row {index}")
                        _require(np.count_nonzero(arrays[f"{side}_weights"][index]) == len(players),
                                 f"{split}: extra or missing active roster slots at row {index}")
        counts[split] = {"examples": len(audit), "games": int(audit.game_id.nunique())}
        del arrays, home, away
    return {"status": "passed", "model": model, "data_dir": str(directory), "seasons": sorted(seen_seasons),
            "feature_count": len(names), "counts": counts, "training_unique_profiles": fit_count,
            "stint_policy": stint_policy if model == "stints" else None,
            "all_source_stints_retained": keep_all,
            "raw_reconstruction_checked": raw_checks,
            "checks": ["all train/dev/test tensor and audit shapes, values, targets, and counts",
                       "chronological date boundaries and disjoint game groups", "feature and preprocessing consistency"]
                      + (["every eligible raw example", "fresh train-only preprocessing fit", "every player vector and minute weight"] if raw_checks else [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["whole_game", "stints"], required=True)
    parser.add_argument("--seasons", nargs="+", required=True)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    try:
        result = verify_prepared(args.data_dir, args.model, args.seasons, args.raw_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Prepared-data integrity check failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
