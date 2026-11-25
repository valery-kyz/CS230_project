"""Prepare the two retrospective datasets from local NBA tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .features import CLEANING_POLICY, CLEANING_VERSION, clean_profiles, fit_preprocessor, transform
else:
    from features import CLEANING_POLICY, CLEANING_VERSION, clean_profiles, fit_preprocessor, transform

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["season", "season_type", "player_id"]
SIDES = ("home", "away")
SPLITS = ("train", "dev", "test")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def read_games(raw, settings):
    games = pd.read_parquet(raw / "stints/nba_games.parquet")
    games["game_id"] = games.game_id.astype(str)
    games["game_date"] = pd.to_datetime(games.game_date).dt.normalize()
    if games.game_id.duplicated().any() or games.game_date.isna().any():
        raise ValueError("Require one dated record per game")
    # Assign entire dates together: every stint of a game has the same split.
    games["split"] = np.where(games.game_date <= pd.Timestamp(settings["train_end"]), "train",
                              np.where(games.game_date <= pd.Timestamp(settings["dev_end"]), "dev", "test"))
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if set(games.split) != set(SPLITS):
        raise ValueError("All three partitions need games; adjust data/splits.json for other seasons")
    return games


def roster(players, game):
    """Reject incomplete, duplicated or score/minute-inconsistent box scores."""
    if players.empty or players.player_id.duplicated().any():
        return None
    teams = {int(game.home_team_id), int(game.away_team_id)}
    if set(players.team_id.astype(int)) != teams:
        return None
    minutes = pd.to_numeric(players.minutes, errors="coerce").to_numpy(float)
    points = pd.to_numeric(players.pts, errors="coerce").to_numpy(float)
    if not (np.isfinite(minutes).all() and (minutes > 0).all() and np.isfinite(points).all()
            and (points >= 0).all() and (points == np.floor(points)).all()):
        return None
    result = {}
    for side in SIDES:
        team = players.loc[players.team_id.astype(int).eq(int(game[f"{side}_team_id"]))].sort_values("player_id")
        if len(team) < 5 or int(team.pts.sum()) != int(game[f"pbp_final_{side}"]):
            return None
        total = float(team.minutes.sum())
        overtime = round((total - 240.) / 25.)
        if overtime < 0 or abs(total - (240 + 25 * overtime)) > .25:
            return None
        result[side] = team
    totals = [float(result[s].minutes.sum()) for s in SIDES]
    if abs(totals[0] - totals[1]) > .25:
        return None
    game_minutes = 48 + 5 * round((totals[0] - 240) / 25)
    if max(float(result[s].minutes.max()) for s in SIDES) > game_minutes + .25:
        return None
    return result


def select_stints(raw, games, minimum=60., *, keep_all=True):
    """Retain every source row by default; filtering requires keep_all=False.

    In all-stints mode malformed data raise rather than silently dropping rows.
    """
    rows = pd.read_parquet(raw / "stints/nba_5v5_stints.parquet")
    source_count = len(rows)
    if rows[["game_id", "stint_id"]].isna().any().any():
        raise ValueError("Missing source stint identifiers")
    rows["game_id"] = rows.game_id.astype(str)
    if keep_all and not set(rows.game_id) <= set(games.game_id):
        raise ValueError("Every source stint must have game metadata; no rows may be dropped")
    if not keep_all:
        rows = rows.loc[rows.game_id.isin(games.game_id)].copy()
    # Canonical game metadata takes precedence over downloaded stint metadata.
    rows = rows.drop(columns=[c for c in ("season", "season_type", "game_date", "split") if c in rows])
    rows = rows.merge(games[["game_id", "season", "season_type", "game_date", "split"]],
                      on="game_id", how="inner", validate="many_to_one")
    if keep_all and len(rows) != source_count:
        raise ValueError("Joining game metadata changed the source stint count")
    columns = [f"{s}_player_{i}_id" for s in SIDES for i in range(1, 6)]
    ids = rows[columns].to_numpy(float)
    points = rows[["home_points", "away_points"]].to_numpy(float)
    seconds = rows.duration_seconds.to_numpy(float)
    start = rows[["start_home_points", "start_away_points", "start_period", "start_seconds_remaining"]].to_numpy(float)
    if (not np.isfinite(start).all() or np.any(start[:, :3] != np.floor(start[:, :3]))
            or np.any(start[:, :2] < 0) or np.any(start[:, 2] < 1)
            or np.any(start[:, 3] < 0) or np.any(start[:, 3] > np.where(start[:, 2] <= 4, 720., 300.))):
        raise ValueError("Invalid stint starting score, period, or clock")
    valid = (np.isfinite(ids).all(axis=1) & (ids > 0).all(axis=1)
             & (ids == np.floor(ids)).all(axis=1)
             & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(axis=1)
             & np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
             & (points == np.floor(points)).all(axis=1)
             & np.isfinite(seconds) & (seconds > 0)
             & np.isclose((rows.end_tenths - rows.start_tenths) / 10., seconds, atol=.100001))
    if keep_all and not valid.all():
        raise ValueError("Malformed source stints; refusing to silently remove rows: "
                         + ", ".join(rows.loc[~valid, "stint_id"].astype(str).head(5)))
    margin = rows.home_points - rows.away_points
    start_margin = rows.start_home_points - rows.start_away_points
    remaining = rows.start_seconds_remaining
    threshold = np.where(remaining > 540, 25, np.where(remaining > 360, 20, 10))
    candidate = rows.start_period.eq(4) & start_margin.abs().ge(threshold)
    # Existing enriched rows and freshly downloaded rows can share one table.
    # New rows then have null annotations even though the column already exists.
    if "starters_on_court" not in rows or rows.starters_on_court.isna().any():
        roles = pd.read_parquet(raw / "boxscores/player_game_stats.parquet",
                                columns=["game_id", "player_id", "is_starter"])
        roles["game_id"] = roles.game_id.astype(str)
        if roles.duplicated(["game_id", "player_id"]).any():
            raise ValueError("Duplicate player starting roles")
        role_map = roles.set_index(["game_id", "player_id"]).is_starter
        counts = np.zeros(len(rows), dtype=float)
        for column in columns:
            keys = pd.MultiIndex.from_arrays([rows.game_id, rows[column].astype(np.int64)])
            counts += role_map.reindex(keys).to_numpy(dtype=float, na_value=np.nan)
        rows["starters_on_court"] = counts
    starters = pd.to_numeric(rows.starters_on_court, errors="coerce")
    known = starters.loc[candidate].to_numpy(float)
    if not (np.isfinite(known) & (known >= 0) & (known <= 10) & (known == np.floor(known))).all():
        raise ValueError("Missing starter roles for a possible garbage-time stint")
    garbage = candidate & starters.le(2)
    rows["garbage_time"] = garbage
    if not keep_all:
        rows = rows.loc[valid & rows.duration_seconds.ge(minimum) & margin.ne(0) & ~garbage].copy()
    if rows.duplicated(["game_id", "stint_id"]).any():
        raise ValueError("Duplicate game/stint keys")
    rows["margin"] = rows.home_points - rows.away_points
    # Match the existing unfiltered experiment: win=1, draw=0.5, loss=0.
    rows["target"] = np.where(rows.margin > 0, 1., np.where(rows.margin < 0, 0., .5)).astype(np.float32)
    rows["score_margin_at_start"] = rows.start_home_points - rows.start_away_points
    rows["elapsed_game_minutes"] = rows.start_tenths / 600.
    return rows.sort_values(["game_date", "game_id", "start_tenths", "end_tenths"]).reset_index(drop=True)


def profile_vectors(raw, requests, training_keys, plan):
    """Fit clipping/imputation/scaling on unique retained training profiles."""
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    source["player_id"] = source.player_id.astype(np.int64)
    if source.duplicated(KEYS).any():
        raise ValueError("Duplicate season/phase/player profile")
    manifest = read_json(raw / "profiles/feature_manifest.json")
    if manifest.get("feature_timing") != "same_season_final":
        raise ValueError("Require explicitly season-final profiles")
    metadata = manifest["features"]
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    if not set(candidates) <= set(source) or len(candidates) != plan["missing_fraction_denominator"]:
        raise ValueError("Profile table disagrees with the feature plan")
    needed = pd.DataFrame(sorted(requests), columns=KEYS)
    source = source.merge(needed, on=KEYS, how="inner", validate="one_to_one")
    present_phases = set(map(tuple, source[["season", "season_type"]].drop_duplicates().to_numpy()))
    if not set(map(tuple, needed[["season", "season_type"]].drop_duplicates().to_numpy())) <= present_phases:
        raise ValueError("An entire requested season/phase has no player profiles")
    cleaned = clean_profiles(source, candidates, metadata, minimum_minutes=30.)
    source_index = pd.MultiIndex.from_frame(source[KEYS])
    requested = pd.MultiIndex.from_frame(needed)
    frame = cleaned.set_axis(source_index).reindex(requested)
    fraction = frame.isna().sum(axis=1).to_numpy(float) / len(candidates)
    frame["has_season_profile"] = (source_index.get_indexer(requested) >= 0).astype(float)
    frame["season_stats_missing_fraction"] = fraction
    values = frame[names].to_numpy(np.float32)
    lookup = {tuple(k): i for i, k in enumerate(needed.to_numpy())}
    positions = np.array(sorted(lookup[k] for k in training_keys), dtype=np.int64)
    binary = [n for n in names if metadata.get(n, {}).get("kind") == "position"
              or n.startswith("POSITION_") or n == "has_season_profile"]
    state = fit_preprocessor(values[positions], names, binary,
                             fixed_ranges={"season_stats_missing_fraction": 1.}, clip_percentiles=(.5, 99.5))
    normalized = transform(values, state)
    return {key: normalized[i] for key, i in lookup.items()}, state


def prepare(model, raw_dir=None, output_dir=None, min_seconds=60., stint_policy="all"):
    if stint_policy not in ("all", "filtered"):
        raise ValueError("Use stint policy all or filtered")
    if not np.isfinite(min_seconds) or min_seconds < 0 or (stint_policy == "filtered" and min_seconds < 60):
        raise ValueError("Filtered mode requires a minimum duration of at least 60 seconds")
    raw = Path(raw_dir or ROOT / "data/raw").resolve()
    name = "stints_unfiltered" if model == "stints" and stint_policy == "all" else model
    output = Path(output_dir or ROOT / "data/processed" / name).resolve()
    if output.exists():
        raise ValueError("Choose a fresh --output-dir to preserve existing data")
    if output == raw or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Keep raw input and prepared output directories separate")
    plan = read_json(ROOT / "data/feature_plan.json")
    settings = read_json(ROOT / "data/splits.json")
    games = read_games(raw, settings)
    requests, training_keys, rosters = set(), set(), {}
    if model == "whole_game":
        players = pd.read_parquet(raw / "boxscores/player_game_stats.parquet")
        players["game_id"] = players.game_id.astype(str)
        players = players.loc[pd.to_numeric(players.minutes, errors="coerce") > 0]
        grouped = {str(k): v for k, v in players.groupby("game_id", sort=False)}
        keep = []
        for _, game in games.iterrows():
            result = roster(grouped.get(game.game_id, pd.DataFrame()), game)
            if result is not None and game.game_id not in settings.get("whole_game_exclusions", {}):
                rosters[game.game_id] = result
                keep.append(game.game_id)
        rows = games.loc[games.game_id.isin(keep)].copy().reset_index(drop=True)
        rows["margin"] = rows.pbp_final_home - rows.pbp_final_away
        rows = rows.loc[rows.margin.ne(0)].reset_index(drop=True)
    else:
        rows = select_stints(raw, games, min_seconds, keep_all=stint_policy == "all")
    for _, row in rows.iterrows():
        for side in SIDES:
            ids = rosters[row.game_id][side].player_id if model == "whole_game" else [
                row[f"{side}_player_{i}_id"] for i in range(1, 6)]
            keys = {(row.season, row.season_type, int(p)) for p in ids}
            requests.update(keys)
            if row.split == "train":
                training_keys.update(keys)
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    max_players = max(len(team) for result in rosters.values() for team in result.values()) if rosters else 5
    output.mkdir(parents=True)
    counts = {}
    for split in SPLITS:
        selected = rows.loc[rows.split.eq(split)].reset_index(drop=True)
        if selected.empty:
            raise ValueError(f"No examples remain for {split}")
        arrays = {s: np.zeros((len(selected), max_players, len(plan["feature_names"])), np.float32) for s in SIDES}
        if model == "whole_game":
            arrays.update({s + "_weights": np.zeros((len(selected), max_players), np.float32) for s in SIDES})
        for i, row in selected.iterrows():
            for side in SIDES:
                ids = rosters[row.game_id][side].player_id.tolist() if model == "whole_game" else [
                    row[f"{side}_player_{j}_id"] for j in range(1, 6)]
                arrays[side][i, :len(ids)] = [vectors[(row.season, row.season_type, int(p))] for p in ids]
                if model == "whole_game":
                    minutes = rosters[row.game_id][side].minutes.to_numpy(float)
                    arrays[side + "_weights"][i, :len(ids)] = (minutes / minutes.sum()).astype(np.float32)
        if model == "whole_game":
            arrays["score"] = selected.margin.to_numpy(np.float32)
        else:
            arrays.update(context=np.column_stack((selected.score_margin_at_start / 20.,
                          selected.elapsed_game_minutes / 48.)).astype(np.float32),
                          margin=selected.margin.to_numpy(np.float32), target=selected.target.to_numpy(np.float32),
                          duration_seconds=selected.duration_seconds.to_numpy(np.float32))
        np.savez_compressed(output / f"{split}.npz", **arrays)
        selected["array_index"] = np.arange(len(selected))
        selected.to_parquet(output / f"{split}_audit.parquet", index=False)
        counts[split] = {"examples": len(selected), "games": int(selected.game_id.nunique())}
    write_json(output / "preprocessing.json", state)
    target = ("expected stint outcome score: home win=1, tie=0.5, away win=0" if model == "stints" and stint_policy == "all"
              else "home outscored away; tied intervals excluded")
    write_json(output / "feature_manifest.json", dict(analysis_mode="retrospective_same_season_end",
               feature_timing="same_season_final", feature_names=plan["feature_names"],
               feature_count=len(plan["feature_names"]), sample_unit=model,
               cleaning_version=CLEANING_POLICY, cleaning_policy_version=CLEANING_VERSION,
               target=target))
    summary = dict(model=model, counts=counts, min_stint_seconds=0. if model == "stints" and stint_policy == "all" else min_seconds,
                   splits=settings, training_unique_profiles=state["training_unique_profiles"],
                   cleaning_version=CLEANING_POLICY, cleaning_policy_version=CLEANING_VERSION)
    if model == "stints":
        source_count = len(pd.read_parquet(raw / "stints/nba_5v5_stints.parquet", columns=["stint_id"]))
        summary.update(stint_policy=stint_policy, source_stints=source_count, retained_stints=len(rows),
                       excluded_stints=source_count-len(rows), ties=int(rows.margin.eq(0).sum()),
                       short_stints_under_60=int(rows.duration_seconds.lt(60).sum()),
                       garbage_time_stints=int(rows.garbage_time.sum()),
                       targets={"home_win": 1., "tie": .5, "away_win": 0.})
    write_json(output / "summary.json", summary)
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["whole_game", "stints"], required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--min-seconds", type=float, default=60.,
                        help="Minimum duration for --stint-policy filtered only; ignored by all")
    parser.add_argument("--stint-policy", choices=["all", "filtered"], default="all",
                        help="Default all retains short, tied and garbage-time stints; filtered reproduces the previous cohort")
    args = parser.parse_args()
    prepare(args.model, args.raw_dir, args.output_dir, args.min_seconds, args.stint_policy)


if __name__ == "__main__":
    main()
