"""Prepare one audited cohort and its aligned, normalized game inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..seasons import COMPARISON_TIMINGS, GAME_PHASES, GAME_SEASONS, PROFILE_SEASON_BY_GAME, TRAINING_WINDOWS, profile_sources
from .game_ids import NO_EXACT_LINEUP, normalize_game_id
from .overlap import LINEUP_COLUMNS, build_overlap
from .profiles import PROFILE_KEYS, clean_profile_rows, fit_training_profiles, load_feature_plan, merge_profile_sources, transform


GAME_FIELDS = ("game_id", "season", "season_type", "game_date")
TEAM_FIELDS = ("home_team_id", "away_team_id")
FINAL_FIELDS = ("pbp_final_home", "pbp_final_away")
PARTITIONS = ("train", "validation", "test")
TRAIN_END, VALIDATION_END = "2025-11-07", "2026-01-30"

TABLES = {
    "discovery": ("stints/discovered_games.parquet", (*GAME_FIELDS, *TEAM_FIELDS)),
    "canonical": ("stints/nba_games.parquet", (*GAME_FIELDS, *TEAM_FIELDS, *FINAL_FIELDS)),
    "stints": ("stints/nba_5v5_stints.parquet", (*GAME_FIELDS, *TEAM_FIELDS, "start_tenths", "end_tenths",
              "duration_seconds", *LINEUP_COLUMNS["home"], *LINEUP_COLUMNS["away"])),
    "box_games": ("boxscores/player_game_games.parquet", (*GAME_FIELDS, *TEAM_FIELDS)),
    "players": ("boxscores/player_game_stats.parquet", (*GAME_FIELDS, "team_id", "player_id", "minutes", "pts", "is_home")),
    "profiles": ("profiles/profiles.parquet", tuple(PROFILE_KEYS)),
}
PROFILE_MANIFEST = "profiles/feature_manifest.json"


def active_roster_order(player_ids, minutes):
    """Return source indices of active players in ascending player-ID order."""
    ids = np.asarray(player_ids, dtype=float)
    exposure = np.asarray(minutes, dtype=float)

    if ids.ndim != 1 or exposure.shape != ids.shape:
        raise ValueError("Player IDs and minutes must be aligned vectors")
    if not ((np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))).all()
            and len(np.unique(ids)) == len(ids)):
        raise ValueError("Player IDs must be distinct positive integers")
    if not (np.isfinite(exposure) & (exposure >= 0)).all():
        raise ValueError("Official minutes must be finite and nonnegative")

    active = np.flatnonzero(exposure > 0)
    if not len(active):
        raise ValueError("The roster has no active players")

    return active[np.argsort(ids[active])]


def minute_shares(minutes):
    minutes = np.asarray(minutes, dtype=np.float64)
    return minutes / minutes.sum()


def pad_game_inputs(home, away, home_minutes, away_minutes, roster_width, overlaps=None):
    """Build the named arrays for one roster-aligned game, before batching."""
    result = {}

    # Pad each roster and its minute shares to the same fixed width.
    for side, values, minutes in (("home", home, home_minutes), ("away", away, away_minutes)):
        if len(values) != len(minutes) or len(values) > roster_width:
            raise ValueError(f"{side} active roster does not fit the input schema")
        features = np.zeros((roster_width, values.shape[1]), dtype=np.float32)
        weights = np.zeros(roster_width, dtype=np.float32)
        features[:len(values)] = values
        weights[:len(values)] = minute_shares(minutes)
        result[side] = features
        result[f"{side}_weights"] = weights

    # Preserve the same player-slot order in the overlap matrices.
    if overlaps is not None:
        for name, values in overlaps.items():
            matrix = np.zeros((roster_width, roster_width), dtype=np.float32)
            matrix[:values.shape[0], :values.shape[1]] = values
            result[name] = matrix

    return result


def _load_snapshot(raw_dir, feature_plan, seasons, profile_timing, profile_dirs):
    files = [path for path, _ in TABLES.values()] + [PROFILE_MANIFEST]
    missing = [path for path in files if not (raw_dir / path).is_file()]
    if missing:
        raise ValueError("Missing raw files: " + ", ".join(missing))

    tables = {}
    coverage_issues = []
    game_pairs = {(season, phase) for season in GAME_SEASONS for phase in GAME_PHASES}
    profile_pairs = {key for season in seasons for phase in GAME_PHASES
                     for key in profile_sources(PROFILE_SEASON_BY_GAME[season], season, phase, profile_timing)}

    # Validate the source feature definitions before merging snapshots.
    metadata = json.loads((raw_dir / PROFILE_MANIFEST).read_text())
    descriptors = metadata.get("features")
    if not isinstance(descriptors, dict):
        raise ValueError(f"{PROFILE_MANIFEST} must contain feature descriptors")
    missing_descriptors = set(feature_plan["source_feature_names"]) - set(descriptors)
    if missing_descriptors:
        raise ValueError(f"{PROFILE_MANIFEST} is missing feature descriptors: {', '.join(sorted(missing_descriptors))}")

    # Load each raw table and check its required columns and season coverage.
    for name, (path, fields) in TABLES.items():
        frame = pd.read_parquet(raw_dir / path)
        required = set(fields)
        if name == "profiles":
            required.update(feature_plan["source_feature_names"])
        if required - set(frame.columns):
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(required - set(frame.columns)))}")

        if name == "profiles" and profile_dirs:
            if frame.duplicated(PROFILE_KEYS).any():
                raise ValueError(f"Duplicate player profile keys in {path}")
            frame = merge_profile_sources(frame, profile_dirs, descriptors, feature_plan["source_feature_names"])

        expected = profile_pairs if name == "profiles" else game_pairs
        observed = set(zip(frame.season, frame.season_type))
        if expected - observed:
            cells = ", ".join(f"{season} {phase}" for season, phase in sorted(expected - observed))
            coverage_issues.append(f"{path}: {cells}")
        tables[name] = frame

    if coverage_issues:
        raise ValueError("Missing required season/phase coverage: " + "; ".join(coverage_issues))

    # Filter relevant seasons and standardize identifiers and dates.
    for name, frame in tables.items():
        if name == "profiles":
            relevant = pd.MultiIndex.from_frame(frame[["season", "season_type"]]).isin(profile_pairs)
            frame = frame.loc[relevant].copy()

            ids = pd.to_numeric(frame.player_id, errors="coerce").to_numpy(float)
            if not (np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))).all():
                raise ValueError("Profile player IDs must be positive integers")
            frame["player_id"] = ids.astype(np.int64)
            if frame.duplicated(PROFILE_KEYS).any():
                raise ValueError("Duplicate player profile keys")
        else:
            relevant = frame.season.isin(GAME_SEASONS) & frame.season_type.isin(GAME_PHASES)
            frame = frame.loc[relevant].copy()

            frame["game_id"] = frame.game_id.map(normalize_game_id)
            dates = pd.to_datetime(frame.game_date, format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
            frame["game_date"] = dates.where(dates.notna(), None)
            if name in ("discovery", "canonical", "box_games") and frame.game_id.duplicated().any():
                raise ValueError(f"{TABLES[name][0]} contains duplicate game IDs")

        tables[name] = frame

    return tables, metadata


def _source_exclusions(raw_dir):
    report = raw_dir / "stints/source_game_exclusions.json"
    if not report.is_file():
        report = raw_dir / "stints/seed_source_game_exclusions.json"
    if not report.is_file():
        return {}

    rows = json.loads(report.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{report.name} must contain a list of source game exclusions")

    return {normalize_game_id(row["game_id"]): row for row in rows if row.get("reason") == NO_EXACT_LINEUP}


def _game_rosters(game, box_game, players, stints):
    # Check that all sources describe the same game and teams.
    if game["game_date"] is None:
        raise ValueError("invalid game date")
    home_team, away_team = (game[key] for key in TEAM_FIELDS)
    teams = np.asarray([home_team, away_team], dtype=float)
    if not (np.isfinite(teams) & (teams > 0) & (teams == np.floor(teams))).all() or home_team == away_team:
        raise ValueError("invalid home or away team ID")

    if any(game[key] != box_game[key] for key in (*GAME_FIELDS, *TEAM_FIELDS)):
        raise ValueError("box-score game metadata differs from discovery")
    if any(not stints[key].eq(game[key]).all() for key in (*GAME_FIELDS, *TEAM_FIELDS)):
        raise ValueError("stint game metadata differs from discovery")
    if any(not players[key].eq(game[key]).all() for key in GAME_FIELDS):
        raise ValueError("box-score player metadata differs from discovery")

    # Reconcile the final score across the play-by-play and box score.
    final = np.asarray([game[key] for key in FINAL_FIELDS], dtype=float)
    if not (np.isfinite(final) & (final >= 0) & (final == np.floor(final))).all() or final[0] == final[1]:
        raise ValueError("play-by-play final must contain a decisive score")
    for index, key in enumerate(FINAL_FIELDS):
        value = box_game.get(key)
        if pd.notna(value) and float(value) != final[index]:
            raise ValueError("box-score final differs from play-by-play")

    # Validate player statistics and select the active rosters.
    players = players.copy()
    for field in ("team_id", "player_id", "minutes", "pts"):
        players[field] = pd.to_numeric(players[field], errors="coerce")
    if not players.team_id.isin(teams).all() or not players.is_home.eq(players.team_id.eq(home_team)).all():
        raise ValueError("box-score player teams differ from game metadata")

    order = active_roster_order(players.player_id, players.minutes)
    if not (np.isfinite(players.pts) & players.pts.ge(0) & players.pts.eq(np.floor(players.pts))).all():
        raise ValueError("invalid box-score player points")
    if players.loc[players.minutes.eq(0), "pts"].ne(0).any():
        raise ValueError("zero-minute player has nonzero points")
    if "minutes_seconds" in players and not np.allclose(
        pd.to_numeric(players.minutes_seconds, errors="coerce"), players.minutes * 60, atol=0.100001, rtol=1e-8
    ):
        raise ValueError("box-score minutes and seconds disagree")

    home, away = (players.iloc[order].loc[lambda rows: rows.team_id.eq(team)] for team in teams)
    if min(len(home), len(away)) < 5:
        raise ValueError("each team needs at least five active players")
    if not np.array_equal([home.pts.sum(), away.pts.sum()], final):
        raise ValueError("summed player points differ from play-by-play")

    # Infer and reconcile overtime from the official team minute totals.
    totals = np.array([home.minutes.sum(), away.minutes.sum()])
    overtime = np.rint((totals - 240) / 25).astype(int)
    if (np.any(overtime < 0) or overtime[0] != overtime[1] or abs(totals[0] - totals[1]) > 0.25
            or np.any(np.abs(totals - (240 + 25 * overtime)) > 0.25)):
        raise ValueError("official team minutes do not agree on regulation or overtime")
    game_minutes = 48 + 5 * int(overtime[0])

    return home, away, game_minutes, final.astype(int)


def _build_cohort(tables, source_exclusions):
    canonical = tables["canonical"].set_index("game_id", drop=False).to_dict("index")
    box_games = tables["box_games"].set_index("game_id", drop=False).to_dict("index")
    stints = dict(iter(tables["stints"].groupby("game_id", sort=False)))
    players = dict(iter(tables["players"].groupby("game_id", sort=False)))
    discovery = tables["discovery"].sort_values(["game_date", "game_id"])

    games, exclusions, gaps = [], [], []
    components = (("canonical", canonical), ("stints", stints), ("box_games", box_games), ("players", players))

    for record in discovery.to_dict("records"):
        game_id = record["game_id"]
        identity = {key: record[key] for key in GAME_FIELDS}

        # Distinguish documented rotation defects from missing downloads.
        missing = [TABLES[name][0] for name, values in components if game_id not in values]
        if missing:
            documented = source_exclusions.get(game_id, {})
            missing_stints = game_id not in canonical or game_id not in stints
            if missing_stints and all(documented.get(key) == identity[key] for key in GAME_FIELDS[1:]):
                exclusions.append({**identity, "reason": documented["reason"]})
            else:
                gaps.append({**identity, "missing_components": missing})
            continue

        # Admit games only when the rosters and overlap pass validation.
        game = canonical[game_id]
        try:
            if any(game[key] != record[key] for key in (*GAME_FIELDS, *TEAM_FIELDS)):
                raise ValueError("play-by-play metadata differs from discovery")
            home, away, game_minutes, final = _game_rosters(game, box_games[game_id], players[game_id], stints[game_id])
            overlap = build_overlap(stints[game_id], home, away, game_minutes)
        except (TypeError, ValueError) as error:
            exclusions.append({**identity, "reason": str(error)})
            continue

        info = {**identity, "home_team_id": int(game["home_team_id"]), "away_team_id": int(game["away_team_id"]),
                "home_points": int(final[0]), "away_points": int(final[1])}
        games.append((info, home, away, overlap))

    return games, exclusions, gaps


def _split_games(games, strategy, seed=42):
    if strategy == "shuffled":
        total = len(games)
        train = round(total * 2743 / 3914)
        validation = round(total * 582 / 3914)
        order = np.random.default_rng(seed).permutation(total)
        partitions = np.split(order, [train, train + validation])
        result = {name: [games[index] for index in indices] for name, indices in zip(PARTITIONS, partitions)}
    elif strategy == "chronological":
        result = {name: [] for name in PARTITIONS}
        for game in games:
            day = game[0]["game_date"]
            partition = "train" if day <= TRAIN_END else "validation" if day <= VALIDATION_END else "test"
            result[partition].append(game)
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    if any(not result[name] for name in PARTITIONS):
        raise ValueError("Eligible games must populate each of train, validation, and test")

    return result


def _profile_keys(game, players, timing, available):
    season = game["season"]
    first, *fallback = profile_sources(PROFILE_SEASON_BY_GAME[season], season, game["season_type"], timing)
    keys = [(*first, int(player)) for player in players]
    if fallback:
        keys = [key if key in available else (*fallback[0], key[-1]) for key in keys]

    return keys


def _save_partition(path, games, normalized, key_rows, timing, roster_width, game_index, roster_index):
    game_ids, margins = [], []
    count, features = len(games), normalized.shape[1]

    # Allocate the batched player features, minute shares, and overlap matrices.
    arrays = {side: np.empty((count, roster_width, features), dtype=np.float32) for side in ("home", "away")}
    for name in ("home_weights", "away_weights"):
        arrays[name] = np.empty((count, roster_width), dtype=np.float32)
    for name in ("home_coplay", "away_coplay", "cross_coplay"):
        arrays[name] = np.empty((count, roster_width, roster_width), dtype=np.float32)

    matched_slots, matched_share, total_share = 0, 0.0, 0.0
    current_share = 0.0
    total_slots = 0

    for row, (game, home, away, overlap) in enumerate(games):
        game_ids.append(game["game_id"])
        margins.append(game["home_points"] - game["away_points"])
        game_index.append({**game, "partition": path.stem, "row": row})

        # Map each active player to a normalized profile; -1 is the missing-profile row.
        profile_values = {}
        for side, roster in (("home", home), ("away", away)):
            keys = _profile_keys(game, roster.player_id, timing, key_rows)
            shares = minute_shares(roster.minutes)
            indices = [key_rows.get(key, -1) for key in keys]
            profile_values[side] = normalized[indices]

            # Record player slots and profile coverage for inspection.
            for slot, (key, index, minutes, share) in enumerate(zip(keys, indices, roster.minutes, shares)):
                profile_season, phase, player_id = key
                matched = index != -1
                roster_index.append({"game_id": game["game_id"], "side": side, "slot": slot,
                                     "player_id": player_id, "minutes": float(minutes), "weight": float(share),
                                     "profile_season": profile_season, "profile_season_type": phase})
                matched_slots += int(matched)
                matched_share += share if matched else 0.0
                current_share += share if matched and profile_season == game["season"] else 0.0
                total_share += share
                total_slots += 1

        inputs = pad_game_inputs(profile_values["home"], profile_values["away"], home.minutes, away.minutes,
                                 roster_width, overlap)
        for name, values in inputs.items():
            arrays[name][row] = values

    arrays["game_id"] = np.asarray(game_ids, dtype=str)
    arrays["margin"] = np.asarray(margins, dtype=np.float64)
    arrays["home_win"] = (arrays["margin"] > 0).astype(np.uint8)
    np.savez(path, **arrays)

    dates = [game[0]["game_date"] for game in games]
    detail = {
        "count": count, "first_date": min(dates), "last_date": max(dates),
        "array_shapes": {name: list(values.shape) for name, values in arrays.items()},
        "profile_coverage": {"matched_slots": matched_slots, "active_slots": total_slots,
                             "slot_fraction": matched_slots / total_slots,
                             "minute_share_fraction": float(matched_share / total_share)},
    }
    if timing != "opening":
        detail["profile_coverage"]["current_season_minute_share_fraction"] = float(current_share / total_share)

    return detail


def prepare(raw_dir, output_dir, split_strategy="shuffled", *, training_seasons=None,
            profile_timing="opening", profile_dirs=(), seed=42) -> dict:
    """Read local inputs, prepare aligned partitions, and return the audit manifest."""
    raw_dir, output_dir = Path(raw_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(raw_dir):
        raise ValueError("Prepared output must be outside the raw input directory")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Use a new or empty prepared output directory: {output_dir}")
    if training_seasons is not None and (training_seasons not in TRAINING_WINDOWS or split_strategy != "shuffled"):
        raise ValueError("Matched comparisons use 3, 6, or 9 training seasons and shuffled games")
    if profile_timing not in ("opening", *COMPARISON_TIMINGS):
        raise ValueError(f"Unknown profile timing: {profile_timing}")

    # Load and audit the raw cohort before creating any prepared outputs.
    seasons = GAME_SEASONS[-training_seasons:] if training_seasons is not None else GAME_SEASONS
    profile_dirs = tuple(Path(folder).resolve() for folder in profile_dirs)
    feature_plan = load_feature_plan()
    tables, metadata = _load_snapshot(raw_dir, feature_plan, seasons, profile_timing, profile_dirs)
    cohort, exclusions, gaps = _build_cohort(tables, _source_exclusions(raw_dir))
    roster_width = max(max(len(home), len(away)) for _, home, away, _ in cohort)

    # Assign entire games to partitions and retain the preprocessing fit cohort.
    if training_seasons is None:
        partitions = _split_games(cohort, split_strategy, seed)
        fit_games = partitions["train"]
    else:
        recent = GAME_SEASONS[-3:]
        cohort = [row for row in cohort if row[0]["season"] in seasons]
        partitions = _split_games([row for row in cohort if row[0]["season"] in recent], "shuffled", seed)
        fit_games = partitions["train"]
        # The archived runs add each three-season block after the newer training games.
        partitions["train"] = fit_games.copy()
        for start, stop in ((-6, -3), (-9, -6)):
            older = GAME_SEASONS[start:stop]
            partitions["train"].extend(row for row in cohort if row[0]["season"] in older)
        exclusions = [row for row in exclusions if row["season"] in seasons]
        gaps = [row for row in gaps if row["season"] in seasons]

    # Keep only source rows that occur in eligible rosters. The same prior-season
    # key can occur in several partitions and is fitted at most once.
    profiles = tables["profiles"]
    index = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS])
    available = set(index)
    requested = {key for game, home, away, _ in cohort for side in (home, away)
                 for key in _profile_keys(game, side.player_id, profile_timing, available)}
    profiles = profiles.loc[index.isin(requested)].sort_values(PROFILE_KEYS).reset_index(drop=True)
    descriptors = metadata["features"]
    cleaned = clean_profile_rows(profiles, feature_plan, descriptors)
    key_rows = {key: row for row, key in enumerate(profiles[PROFILE_KEYS].itertuples(index=False, name=None))}

    # Fit preprocessing only on distinct profiles present in the training cohort.
    training_keys = {key for game, home, away, _ in fit_games for side in (home, away)
                     for key in _profile_keys(game, side.player_id, profile_timing, key_rows)}
    training_rows = sorted(key_rows[key] for key in training_keys if key in key_rows)
    state = fit_training_profiles(cleaned[training_rows], feature_plan, descriptors)

    missing_profile = clean_profile_rows([None], feature_plan, descriptors)
    normalized = transform(np.vstack((cleaned, missing_profile)), state)

    game_index, roster_index = [], []
    manifest = {
        "source": metadata.get("source", "nba"), "raw_directory": str(raw_dir),
        "split_strategy": split_strategy,
        "split_settings": {"seed": seed} if split_strategy == "shuffled" else {
            "train_end": TRAIN_END, "validation_end": VALIDATION_END,
        },
        "roster_width": roster_width,
        "feature_names": feature_plan["feature_names"],
        "profile_feature_descriptors": descriptors,
        "profile_season_by_game": PROFILE_SEASON_BY_GAME,
        "discovered_games": int(tables["discovery"].season.isin(seasons).sum()), "eligible_games": len(cohort),
        "acquisition_gaps": gaps, "exclusions": exclusions,
    }
    if profile_timing != "opening" or training_seasons is not None:
        manifest["profile_timing"] = profile_timing
    if training_seasons is not None:
        manifest.update(training_seasons=training_seasons, preprocessing_fit_games=len(fit_games))
    if profile_dirs:
        manifest["supplemental_profile_directories"] = [str(folder) for folder in profile_dirs]

    # Stage all prepared files together before publishing the output directory.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temporary:
        work = Path(temporary)
        manifest["partitions"] = {
            name: _save_partition(work / f"{name}.npz", games, normalized, key_rows, profile_timing,
                                  roster_width, game_index, roster_index)
            for name, games in partitions.items()
        }

        game_frame = pd.DataFrame(game_index)
        game_frame.to_parquet(work / "games.parquet", index=False)
        pd.DataFrame(roster_index).to_parquet(work / "rosters.parquet", index=False)
        profile_index = pd.concat((profiles[PROFILE_KEYS], pd.DataFrame(cleaned, columns=feature_plan["feature_names"])), axis=1)
        profile_index.to_parquet(work / "profiles.parquet", index=False)

        eligible_counts = game_frame.groupby(["season", "season_type"]).size()
        manifest["season_phase_counts"] = [
            {"season": season, "season_type": phase, "discovered": int(count),
             "eligible": int(eligible_counts.get((season, phase), 0))}
            for (season, phase), count in tables["discovery"].groupby(["season", "season_type"]).size().items()
            if season in seasons
        ]

        (work / "preprocessing.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

        if output_dir.is_dir():
            output_dir.rmdir()  # Only an empty destination may be replaced.
        work.rename(output_dir)

    return manifest
