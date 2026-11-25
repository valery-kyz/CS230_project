"""Read-only structural, join and source-coverage checks for downloaded NBA data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import ROOT, roster

PHASES = ("Regular Season", "Playoffs")
PROFILE_KEYS = ["season", "season_type", "player_id"]
GAME_META = ["season", "season_type", "game_date", "home_team_id", "away_team_id"]
PLAYER_IDS = [f"{side}_player_{i}_id" for side in ("home", "away") for i in range(1, 6)]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path, columns):
    try:
        frame = pd.read_parquet(path)
    except Exception as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
    missing = set(columns) - set(frame)
    _require(not missing, f"{path}: missing columns {sorted(missing)}")
    _require(len(frame) > 0, f"{path}: table is empty")
    return frame


def _json(path):
    try:
        return json.loads(path.read_text())
    except Exception as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def _integer(frame, columns, label, *, positive=False):
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid = np.isfinite(values) & (values == np.floor(values))
    valid &= values > 0 if positive else values >= 0
    _require(valid.all(), f"{label}: invalid {'positive' if positive else 'nonnegative'} integer in {columns}")


def _keys(frame, columns, label):
    _require(not frame[columns].isna().any().any(), f"{label}: null key in {columns}")
    _require(not frame.duplicated(columns).any(), f"{label}: duplicate key in {columns}")


def _game_ids(frame, label):
    _require(frame.game_id.notna().all(), f"{label}: null game ID")
    _require(frame.game_id.astype(str).str.fullmatch(r"\d{10}").all(),
             f"{label}: game IDs must be ten-digit strings")
    frame["game_id"] = frame.game_id.astype(str)


def _metadata(frame, canonical, label):
    """Compare only canonical-game rows; unused historical box scores are audited."""
    current = frame.loc[frame.game_id.isin(canonical.index)]
    for field in GAME_META:
        if field not in current:
            continue
        actual = current[field]
        expected = current.game_id.map(canonical[field])
        if field == "game_date":
            actual = pd.to_datetime(actual, errors="coerce").dt.normalize()
            expected = pd.to_datetime(expected, errors="coerce").dt.normalize()
        _require(actual.notna().all() and actual.eq(expected).all(),
                 f"{label}: {field} disagrees with canonical game metadata")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_rotation_exclusions(raw, games, discovered):
    """Prove missing games have no exact 5-vs-5 intervals in cached responses.

    Only the specific reconstruction failure is eligible; HTTP failures,
    missing caches, readable/reconstructable games, and other errors still fail.
    The current builders share nba_games, so this cohort policy applies to both
    models. Source tables and caches are never edited by this function.
    """
    from ..download.stints import build_lineup_intervals, orient_rotations

    missing = discovered.loc[~discovered.game_id.isin(games.game_id)].sort_values("game_id")
    failure_path = raw / "stints/failures.csv"
    _require(failure_path.is_file(), "Missing stint failures.csv for exclusion audit")
    failures = pd.read_csv(failure_path, dtype={"game_id": str})
    _require({"game_id", "error"} <= set(failures), "Invalid stint failure report")
    _keys(failures, ["game_id"], "stint failures")
    _require(set(failures.game_id) == set(missing.game_id),
             "Stint failures do not exactly match missing discovered games")
    expected_error = "No valid exact 5-vs-5 intervals reconstructed"
    _require(failures.error.eq(expected_error).all(),
             "Only proven rotation reconstruction failures may be excluded; resolve other errors first")
    exclusions = []
    for row in missing.itertuples(index=False):
        directory = raw / "stints/cache" / row.season
        paths = [directory / f"{row.game_id}_rotation_{side}.parquet" for side in ("home", "away")]
        paths.append(directory / f"{row.game_id}_pbp.parquet")
        _require(all(path.is_file() for path in paths), f"{row.game_id}: incomplete source caches; cannot exclude")
        hashes = {str(path.relative_to(raw)): _sha256(path) for path in paths}
        home, away = orient_rotations(pd.read_parquet(paths[0]), pd.read_parquet(paths[1]),
                                       int(row.home_team_id), int(row.away_team_id))
        pbp = pd.read_parquet(paths[2], columns=["clock", "period"])
        _require(not pbp.empty, f"{row.game_id}: empty play-by-play cache; resolve collection first")
        _require(build_lineup_intervals(home, away).empty,
                 f"{row.game_id}: cached rotations now yield valid stints; rerun collection instead of excluding")
        _require(hashes == {str(path.relative_to(raw)): _sha256(path) for path in paths},
                 f"{row.game_id}: source caches changed during audit")
        quality = {}
        for side, frame in (("home", home), ("away", away)):
            start = pd.to_numeric(frame.IN_TIME_REAL, errors="coerce")
            end = pd.to_numeric(frame.OUT_TIME_REAL, errors="coerce")
            quality[side] = {"rotation_rows": len(frame),
                             "nonpositive_or_missing_intervals": int((start.isna() | end.isna() | end.le(start)).sum())}
        exclusions.append({"game_id": str(row.game_id), "season": row.season, "season_type": row.season_type,
            "game_date": str(pd.Timestamp(row.game_date).date()),
            "reason": "no_valid_exact_5v5_intervals_in_cached_rotations",
            "scope": "shared_whole_game_and_stint_cohort", "rotation_quality": quality,
            "cache_sha256": hashes})
    return exclusions


def _validate_row_exclusions(profiles, manifest, collection, audit_path):
    """Validate explicitly omitted optional-defense rows without inventing metrics.

    Older datasets have no row-exclusion audit. New datasets must preserve the
    same exact audit in the sidecar, feature manifest, and collection report.
    """
    collection = collection or {}
    fields = ("source_row_exclusions", "source_row_exclusion_count")
    declared = audit_path.exists() or any(field in document for document in (manifest, collection) for field in fields)
    if not declared:
        return []
    _require(audit_path.is_file(), "profiles: row-exclusion audit sidecar is missing")
    exclusions = _json(audit_path)
    _require(isinstance(exclusions, list), "profiles: row-exclusion audit must be a list")
    for label, document in (("manifest", manifest), ("collection report", collection)):
        _require(document.get("source_row_exclusions") == exclusions,
                 f"profiles: {label} row exclusions disagree with the sidecar audit")
        count = document.get("source_row_exclusion_count")
        _require(isinstance(count, int) and not isinstance(count, bool) and count == len(exclusions),
                 f"profiles: {label} row-exclusion count disagrees with the audit")
    provenance = {(query["season"], query["season_type"], query["family"], query["query_hash"]): query
                  for query in manifest.get("query_provenance", [])}
    profile_lookup = profiles.set_index(PROFILE_KEYS)
    required_fields = {"season", "season_type", "family", "query_hash", "player_id", "player_name",
                       "raw_row_count", "team_values", "reason", "action"}
    seen, counts = set(), {}
    for entry in exclusions:
        _require(isinstance(entry, dict) and required_fields <= set(entry),
                 "profiles: malformed source-row exclusion")
        player = entry["player_id"]
        _require(isinstance(player, int) and not isinstance(player, bool) and player > 0,
                 "profiles: row-exclusion player ID is invalid")
        query_key = (entry["season"], entry["season_type"], entry["family"], entry["query_hash"])
        key = (*query_key, player)
        _require(key not in seen, "profiles: duplicate query/player row exclusion")
        seen.add(key)
        query = provenance.get(query_key)
        family = manifest.get("families", {}).get(entry["family"], {})
        _require(query is not None and query.get("group") == "ptdef" and query.get("required") is False
                 and family.get("group") == "ptdef" and family.get("required") is False,
                 "profiles: row exclusions must reference a proven optional defense query")
        _require(entry["reason"] == "ambiguous_multi_team_rows_no_unique_aggregate"
                 and entry["action"] == "omit_optional_defense_player_metrics",
                 "profiles: row exclusion has an unsupported reason or action")
        _require(isinstance(entry["player_name"], str), "profiles: row-exclusion player name must be text")
        rows = entry["raw_row_count"]
        _require(isinstance(rows, int) and not isinstance(rows, bool) and rows >= 2,
                 "profiles: ambiguous row exclusion must document multiple raw rows")
        team_values = entry["team_values"]
        _require(isinstance(team_values, dict) and all(isinstance(column, str) and isinstance(values, list)
                 and bool(values) and all(isinstance(value, str) for value in values)
                 for column, values in team_values.items()),
                 "profiles: row-exclusion team values are malformed")
        profile_key = (entry["season"], entry["season_type"], player)
        _require(profile_key in profile_lookup.index,
                 "profiles: excluded defense player has no profile from other source queries")
        metrics = [name for name, description in manifest.get("features", {}).items()
                   if description.get("family") == entry["family"]]
        prefix_metrics = [name for name in profiles if name.startswith(entry["family"] + "_")]
        _require(bool(metrics) and set(metrics) <= set(profiles) and set(metrics) == set(prefix_metrics),
                 "profiles: excluded defense family metrics disagree with the feature manifest")
        _require(profile_lookup.loc[profile_key, metrics].isna().all(),
                 "profiles: excluded defense player's family metrics must remain missing")
        counts[query_key] = counts.get(query_key, 0) + 1
    for state in collection.get("queries", []):
        if "excluded_players" in state:
            query_key = (state["season"], state["season_type"], state["family"], state["query_hash"])
            _require(state.get("status") == "passed" and state["excluded_players"] == counts.get(query_key, 0),
                     "profiles: query row-exclusion count disagrees with the audit")
    return exclusions


def verify_raw(raw_dir: Path, seasons: list[str], *, strict_collection: bool = False,
               audit_source_exclusions: bool = False) -> dict:
    """Validate local source tables; require discovery/collection receipts when strict.

    Incomplete rotation coverage is explicitly reported, since exact-five-player
    intervals need not cover every scoring play. It is never mistaken for a
    complete game. Full-game scores are checked against complete box scores.
    """
    raw = Path(raw_dir).resolve()
    _require(bool(seasons) and len(seasons) == len(set(seasons)), "Provide distinct expected seasons")
    expected_phases = {(season, phase) for season in seasons for phase in PHASES}
    paths = {
        "games": raw / "stints/nba_games.parquet",
        "stints": raw / "stints/nba_5v5_stints.parquet",
        "boxscore_games": raw / "boxscores/player_game_games.parquet",
        "players": raw / "boxscores/player_game_stats.parquet",
        "profiles": raw / "profiles/profiles.parquet",
        "profile_manifest": raw / "profiles/feature_manifest.json",
    }
    games = _read(paths["games"], ["game_id", *GAME_META, "pbp_final_home", "pbp_final_away", "score_matches"])
    stints = _read(paths["stints"], ["game_id", *GAME_META, "stint_id", "start_tenths", "end_tenths",
        "duration_seconds", "home_points", "away_points", "start_home_points", "start_away_points",
        "start_period", "start_seconds_remaining", *PLAYER_IDS])
    box_games = _read(paths["boxscore_games"], ["game_id", *GAME_META])
    players = _read(paths["players"], ["game_id", "season", "season_type", "game_date", "team_id",
        "player_id", "minutes", "pts", "is_starter"])
    profiles = _read(paths["profiles"], PROFILE_KEYS)
    for label, frame in (("games", games), ("stints", stints), ("boxscore games", box_games), ("players", players)):
        _game_ids(frame, label)
    _keys(games, ["game_id"], "games")
    _keys(stints, ["stint_id"], "stints")
    _keys(box_games, ["game_id"], "boxscore games")
    _keys(players, ["game_id", "player_id"], "box scores")
    _keys(profiles, PROFILE_KEYS, "profiles")
    _integer(games, ["home_team_id", "away_team_id"], "games", positive=True)
    _integer(games, ["pbp_final_home", "pbp_final_away"], "games")
    _require(games.home_team_id.ne(games.away_team_id).all(), "games: home and away teams are identical")
    _require(games.pbp_final_home.ne(games.pbp_final_away).all(), "games: tied final score")
    _require(pd.to_datetime(games.game_date, errors="coerce").notna().all(), "games: invalid date")
    actual_phases = set(map(tuple, games[["season", "season_type"]].drop_duplicates().to_numpy()))
    _require(actual_phases == expected_phases,
        f"games: season/phase coverage differs; missing={sorted(expected_phases-actual_phases)}, unexpected={sorted(actual_phases-expected_phases)}")
    canonical = games.set_index("game_id")
    game_ids = set(games.game_id)
    _require(set(stints.game_id) == game_ids, "stints: canonical games and games with stints differ")
    _require(game_ids <= set(box_games.game_id), "boxscore metadata is missing canonical games; rerun boxscores")
    _require(game_ids <= set(players.game_id), "player box scores are missing canonical games; rerun boxscores")
    _require(set(players.game_id) <= set(box_games.game_id), "player box scores have games absent from boxscore completion metadata")
    for label, frame in (("stints", stints), ("boxscore metadata", box_games), ("player box scores", players)):
        _metadata(frame, canonical, label)

    # Every interval has ten distinct real players, positive elapsed time and
    # nonnegative integer scores. Gaps are permitted; overlapping intervals are not.
    _integer(stints, PLAYER_IDS, "stints", positive=True)
    ids = stints[PLAYER_IDS].to_numpy(float)
    _require((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "stints: a lineup repeats a player across its ten slots")
    _integer(stints, ["start_tenths", "end_tenths", "home_points", "away_points", "start_home_points", "start_away_points"], "stints")
    starts, ends = stints.start_tenths.to_numpy(float), stints.end_tenths.to_numpy(float)
    duration = pd.to_numeric(stints.duration_seconds, errors="coerce").to_numpy(float)
    _require((np.isfinite(duration) & (duration > 0) & (ends > starts)).all(), "stints: invalid interval duration")
    _require(np.allclose((ends-starts)/10., duration, rtol=0., atol=.100001), "stints: clock and duration disagree")
    if "duration_minutes" in stints:
        _require(np.allclose(stints.duration_minutes, duration/60., rtol=0., atol=1e-6), "stints: minute and second durations disagree")
    ordered = stints.sort_values(["game_id", "start_tenths", "end_tenths"])
    next_start = ordered.groupby("game_id").start_tenths.shift(-1)
    _require(not next_start.lt(ordered.end_tenths).any(), "stints: overlapping intervals in a game")
    contiguous = next_start.eq(ordered.end_tenths)
    for side in ("home", "away"):
        start_score = ordered[f"start_{side}_points"]
        end_score = start_score + ordered[f"{side}_points"]
        following_score = ordered.groupby("game_id")[f"start_{side}_points"].shift(-1)
        _require(not following_score.lt(start_score).any(), f"stints: decreasing {side} starting score")
        _require(not (contiguous & end_score.ne(following_score)).any(),
                 f"stints: {side} scoring and next interval's starting context disagree")
        _require(end_score.le(ordered.game_id.map(canonical[f"pbp_final_{side}"])).all(),
                 f"stints: {side} starting score plus interval points exceeds final score")
    period = np.where(starts < 28800, starts//7200+1, (starts-28800)//3000+5)
    period_end = np.where(starts < 28800, period*7200, 28800+(period-4)*3000)
    _require(np.array_equal(stints.start_period.to_numpy(), period), "stints: starting period disagrees with elapsed clock")
    _require(np.allclose(stints.start_seconds_remaining, (period_end-starts)/10., rtol=0., atol=.100001),
             "stints: starting period clock disagrees with elapsed clock")
    totals = stints.groupby("game_id")[["home_points", "away_points"]].sum().reindex(games.game_id)
    final = games[["pbp_final_home", "pbp_final_away"]].to_numpy(float)
    _require((totals.to_numpy() <= final).all(), "stints: interval scoring exceeds a game's final score")
    score_matches = np.all(totals.to_numpy() == final, axis=1)
    _require(games.score_matches.isin([True, False]).all() and np.array_equal(games.score_matches.to_numpy(bool), score_matches),
             "games: recorded score_matches flag disagrees with recomputed interval scores")
    for field, actual in (("num_valid_stints", stints.groupby("game_id").size()),
                          ("valid_stint_seconds", stints.groupby("game_id").duration_seconds.sum()),
                          ("stint_home_points", stints.groupby("game_id").home_points.sum()),
                          ("stint_away_points", stints.groupby("game_id").away_points.sum())):
        if field in games:
            present = games[field].notna()
            _require(np.allclose(games.loc[present, field], games.loc[present, "game_id"].map(actual), rtol=0., atol=1e-5),
                     f"games: recorded {field} disagrees with actual interval rows")

    _integer(players, ["player_id", "team_id"], "box scores", positive=True)
    _integer(players, ["pts"], "box scores")
    minutes = pd.to_numeric(players.minutes, errors="coerce").to_numpy(float)
    _require((np.isfinite(minutes) & (minutes >= 0)).all(), "box scores: invalid player minutes")
    _require(players.is_starter.notna().all() and players.is_starter.isin([True, False]).all(), "box scores: invalid starter roles")
    _require(not ((minutes == 0) & players.pts.ne(0)).any(), "box scores: zero-minute player has points")
    if "minutes_seconds" in players:
        _require(np.allclose(players.minutes_seconds, minutes*60., rtol=0., atol=1e-5), "box scores: minute and second values disagree")
    active = players.loc[players.minutes.gt(0) & players.game_id.isin(game_ids)]
    grouped = {str(key): rows for key, rows in active.groupby("game_id", sort=False)}
    bad_rosters = [row.game_id for _, row in games.iterrows() if roster(grouped.get(row.game_id, pd.DataFrame()), row) is None]
    _require(not bad_rosters, f"box scores: incomplete/invalid minutes or final scores in {bad_rosters[:10]}; rerun boxscores with --refresh-cache")
    box_lookup = players.set_index(["game_id", "player_id"])
    starter_counts = np.zeros(len(stints), dtype=np.int64)
    for side in ("home", "away"):
        for index in range(1, 6):
            keys = pd.MultiIndex.from_arrays([stints.game_id, stints[f"{side}_player_{index}_id"]])
            positions = box_lookup.index.get_indexer(keys)
            _require((positions >= 0).all(), f"stints: lineup player absent from game box score ({side} slot {index})")
            _require(np.array_equal(box_lookup.iloc[positions].team_id.to_numpy(), stints[f"{side}_team_id"].to_numpy()),
                     f"stints: lineup player belongs to the wrong team ({side} slot {index})")
            starter_counts += box_lookup.iloc[positions].is_starter.to_numpy(dtype=np.int64)
    if "starters_on_court" in stints:
        supplied = stints.starters_on_court.notna().to_numpy()
        actual = pd.to_numeric(stints.starters_on_court, errors="coerce").to_numpy(float)
        _require(np.array_equal(actual[supplied], starter_counts[supplied]),
                 "stints: supplied starters_on_court disagrees with player box-score starter roles")

    _integer(profiles, ["player_id"], "profiles", positive=True)
    profile_phases = set(map(tuple, profiles[["season", "season_type"]].drop_duplicates().to_numpy()))
    _require(profile_phases == expected_phases, "profiles: expected season/phase coverage is incomplete or has unexpected seasons")
    profile_keys = set(map(tuple, profiles[PROFILE_KEYS].to_numpy()))
    requested = set(map(tuple, active[PROFILE_KEYS].drop_duplicates().to_numpy()))
    for column in PLAYER_IDS:
        requested.update(map(tuple, stints[["season", "season_type", column]].drop_duplicates().to_numpy()))
    missing_profiles = requested-profile_keys
    _require(not missing_profiles, f"profiles: {len(missing_profiles)} required player/season/phase profiles missing, e.g. {sorted(missing_profiles)[:5]}")
    manifest = _json(paths["profile_manifest"])
    _require(manifest.get("feature_timing") == "same_season_final", "profiles: feature manifest must declare same_season_final")
    plan = _json(ROOT / "data/feature_plan.json")
    candidates = plan["source_feature_names"]
    _require(len(candidates) == plan["missing_fraction_denominator"] and len(candidates) == len(set(candidates)), "feature plan: invalid missingness denominator")
    missing_columns = set(candidates)-set(profiles)
    _require(not missing_columns, f"profiles: required source feature columns missing: {sorted(missing_columns)[:10]}")
    _require(set(candidates) <= set(manifest.get("features", {})), "profiles: missing source feature metadata")
    _require(set(plan["feature_names"]) <= set(candidates)|{"has_season_profile", "season_stats_missing_fraction"}, "feature plan: selected inputs lack source columns")
    coverage = {(entry["season"], entry["season_type"]): entry for entry in manifest.get("phase_coverage", [])}
    _require(expected_phases <= set(coverage), "profiles: missing phase collection audit")
    _require(all(coverage[key].get("primary_complete") for key in expected_phases), "profiles: a season/phase has incomplete required source queries")

    discovered_path = raw / "stints/discovered_games.parquet"
    game_exclusions_path = raw / "stints/source_game_exclusions.json"
    game_exclusions = []
    if discovered_path.exists():
        discovered = _read(discovered_path, ["game_id", *GAME_META])
        _game_ids(discovered, "discovered games")
        _keys(discovered, ["game_id"], "discovered games")
        _require(game_ids <= set(discovered.game_id), "Completed games absent from the discovery inventory")
        if game_exclusions_path.exists() or audit_source_exclusions:
            game_exclusions = audit_rotation_exclusions(raw, games, discovered)
            if game_exclusions_path.exists():
                _require(_json(game_exclusions_path) == game_exclusions,
                         "Saved game exclusions disagree with cached source reconstruction; rerun finalize-downloads")
                paths["source_game_exclusions"] = game_exclusions_path
        excluded_ids = {row["game_id"] for row in game_exclusions}
        _require(set(discovered.game_id) == game_ids | excluded_ids,
                 "Game discovery and completed games differ; missing games need a source-quality audit (finalize-downloads)")
        _metadata(discovered, canonical, "discovered games")
        paths["discovery"] = discovered_path
    else:
        _require(not game_exclusions_path.exists(), "Game exclusions require a discovery inventory")
        _require(not strict_collection, "Missing stints/discovered_games.parquet; rerun stints with the staged six-season runner")
    collection_path = raw / "profiles/collection_report.json"
    collection = None
    if collection_path.exists():
        collection = _json(collection_path)
        _require(collection.get("status") == "complete" and collection.get("failure_count") == 0,
                 "profiles: collection is incomplete; rerun the same all-season profiles command")
        _require(set(collection.get("seasons", [])) == set(seasons), "profiles collection report does not cover all requested seasons")
        paths["profile_collection"] = collection_path
    else:
        _require(not strict_collection, "Missing profiles/collection_report.json; collect all requested profiles first")
    exclusions_path = raw / "profiles/source_row_exclusions.json"
    row_exclusions = _validate_row_exclusions(profiles, manifest, collection, exclusions_path)
    if exclusions_path.exists():
        paths["source_row_exclusions"] = exclusions_path
    if strict_collection:
        _require(all(coverage[key].get("all_families_complete") for key in expected_phases), "profiles: source family coverage is incomplete")
    for folder in ("stints", "boxscores"):
        failure_path = raw / folder / "failures.csv"
        if failure_path.exists():
            failures = pd.read_csv(failure_path, dtype={"game_id": str})
            audited = folder == "stints" and bool(game_exclusions)
            _require(failures.empty or audited,
                     f"{failure_path}: unresolved download failures; rerun that collector")
            # audit_rotation_exclusions already proved an exact ID/error match.

    per_phase = [{"season": season, "season_type": phase,
        "games": int(((games.season == season) & (games.season_type == phase)).sum()),
        "stints": int(((stints.season == season) & (stints.season_type == phase)).sum()),
        "profiles": int(((profiles.season == season) & (profiles.season_type == phase)).sum())}
        for season in seasons for phase in PHASES]
    return {"status": "passed", "raw_dir": str(raw), "seasons": list(seasons),
        "counts": {"games": len(games), "stints": len(stints), "player_rows": len(players), "profiles": len(profiles)},
        "feature_count": len(plan["feature_names"]), "phase_counts": per_phase,
        "source_quality": {"games_with_incomplete_rotation_score_coverage": games.loc[~score_matches, "game_id"].tolist(),
            "unused_boxscore_games": sorted(set(box_games.game_id)-game_ids),
            "excluded_game_count": len(game_exclusions), "excluded_games": game_exclusions,
            "source_row_exclusion_count": len(row_exclusions), "source_row_exclusions": row_exclusions},
        "discovery_verified": discovered_path.exists(), "strict_collection": strict_collection,
        "sha256": {name: _sha256(path) for name, path in paths.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--seasons", nargs="+", required=True)
    parser.add_argument("--strict-collection", action="store_true")
    parser.add_argument("--output-report", type=Path)
    args = parser.parse_args()
    try:
        report = verify_raw(args.raw_dir, args.seasons, strict_collection=args.strict_collection)
    except ValueError as error:
        parser.exit(1, f"Raw integrity check failed: {error}\n")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output_report:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
