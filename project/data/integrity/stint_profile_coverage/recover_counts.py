"""Prove missing shot-attempt counts are zero from complete box scores."""

import numpy as np
import pandas as pd

from project.download.catalog import build_queries
from project.download.profiles import load_cached


REGULAR_SEASON = "Regular Season"
PLAYER_KEYS = ["season", "player_id"]
ATTEMPT_TOTALS = {
    "track_catchshoot_CATCH_SHOOT_FG3A": "fg3a",
    "shotloc_SHOT_CORNER_3_FGA": "fg3a",
    "shotloc_SHOT_RESTRICTED_AREA_FGA": "fga",
    "shotloc_SHOT_IN_THE_PAINT_NON_RA_FGA": "fga",
}


def recover_count_zeros(gaps, profiles, box_scores):
    """Return evidence for zero subset counts on same-season regular-season keys.

    The number of distinct positive-minute box scores must equal the official
    games played. Each game must have one valid total for the broader shot
    category. Zero total attempts proves zero attempts in a narrower category.
    Shooting percentages remain undefined, and the source tables are unchanged.
    """
    key_columns = [*PLAYER_KEYS, "feature"]
    if "season_type" in gaps:
        gaps = gaps.loc[gaps.season_type.eq(REGULAR_SEASON)]
        key_columns.insert(1, "season_type")
    candidates = gaps.loc[gaps.feature.isin(ATTEMPT_TOTALS), key_columns].copy()
    candidates["attempts_column"] = candidates.feature.map(ATTEMPT_TOTALS)

    if "season_type" in profiles:
        profiles = profiles.loc[profiles.season_type.eq(REGULAR_SEASON)]
    official = candidates[PLAYER_KEYS].drop_duplicates().merge(
        profiles[[*PLAYER_KEYS, "base_pg_GP"]], on=PLAYER_KEYS, validate="one_to_one"
    ).rename(columns={"base_pg_GP": "expected_games"})
    official["expected_games"] = pd.to_numeric(official.expected_games, errors="coerce")

    attempt_columns = list(dict.fromkeys(ATTEMPT_TOTALS.values()))
    minutes = pd.to_numeric(box_scores.minutes_seconds, errors="coerce")
    regular_games = box_scores.loc[
        box_scores.season_type.eq(REGULAR_SEASON) & np.isfinite(minutes) & minutes.gt(0),
        [*PLAYER_KEYS, "game_id", *attempt_columns],
    ]
    games = official[PLAYER_KEYS].merge(regular_games, on=PLAYER_KEYS, validate="one_to_many")
    games["game_id"] = games.game_id.replace(r"^\s*$", pd.NA, regex=True)
    attempts = games.melt(
        id_vars=[*PLAYER_KEYS, "game_id"], value_vars=attempt_columns,
        var_name="attempts_column", value_name="attempts",
    )
    values = pd.to_numeric(attempts.attempts, errors="coerce")
    values = values.where(np.isfinite(values))
    attempts["attempts"] = values.where(values.ge(0) & values.mod(1).eq(0))

    totals = attempts.groupby([*PLAYER_KEYS, "attempts_column"], observed=True).agg(
        observed_games=("game_id", "nunique"),
        observation_rows=("game_id", "size"),
        valid_attempt_rows=("attempts", "count"),
        total_attempts=("attempts", "sum"),
    ).reset_index()
    result = candidates.merge(official, on=PLAYER_KEYS, validate="many_to_one").merge(
        totals, on=[*PLAYER_KEYS, "attempts_column"], validate="many_to_one"
    )
    proven = (
        result.observed_games.gt(0)
        & result.observed_games.eq(result.expected_games)
        & result.observed_games.eq(result.observation_rows)
        & result.observed_games.eq(result.valid_attempt_rows)
        & result.total_attempts.eq(0)
    )
    evidence = [*key_columns, "attempts_column", "observed_games", "expected_games", "total_attempts"]
    return result.loc[proven, evidence].assign(value=0).sort_values(key_columns).reset_index(drop=True)


def recover_cached_count_zeros(gaps, profiles, cache_dir):
    """Prove zero attempts using cached NBA Base Totals with full exposure.

    Totals queries filter the player position across the league. Require a
    unique player row with official games played and minutes matching the
    official full-season per-game value, which is rounded to one decimal.
    """
    key_columns = [*PLAYER_KEYS, "feature"]
    if "season_type" in gaps:
        gaps = gaps.loc[gaps.season_type.eq(REGULAR_SEASON)]
        key_columns.insert(1, "season_type")
    candidates = gaps.loc[gaps.feature.isin(ATTEMPT_TOTALS), key_columns].copy()
    candidates["attempts_column"] = candidates.feature.map(ATTEMPT_TOTALS)
    evidence = [
        *key_columns, "attempts_column", "observed_games", "expected_games", "total_attempts", "value",
        "source_query_family", "source_query_hash", "observed_minutes", "expected_minutes_per_game",
    ]
    if candidates.empty:
        return pd.DataFrame(columns=evidence)

    if "season_type" in profiles:
        profiles = profiles.loc[profiles.season_type.eq(REGULAR_SEASON)]
    official = candidates[PLAYER_KEYS].drop_duplicates().merge(
        profiles[[*PLAYER_KEYS, "base_pg_GP", "base_pg_MIN"]], on=PLAYER_KEYS, validate="one_to_one"
    ).rename(columns={"base_pg_GP": "expected_games", "base_pg_MIN": "expected_minutes_per_game"})
    official["expected_games"] = pd.to_numeric(official.expected_games, errors="coerce")
    official["expected_minutes_per_game"] = pd.to_numeric(official.expected_minutes_per_game, errors="coerce")

    totals = []
    raw_columns = {"PLAYER_ID": "player_id", "GP": "observed_games", "MIN": "observed_minutes",
                   "FG3A": "fg3a", "FGA": "fga"}
    queries = build_queries(sorted(candidates.season.unique()), [REGULAR_SEASON], ["positions"])
    for query in queries:
        raw = load_cached(cache_dir, query)
        if raw is None:
            raise ValueError(f"Missing NBA Base Totals cache for {query.season} {query.family}")
        distinct = raw.drop_duplicates().drop_duplicates(subset="PLAYER_ID", keep=False)
        row = distinct[list(raw_columns)].rename(columns=raw_columns).apply(pd.to_numeric, errors="coerce")
        totals.append(row.assign(
            season=query.season, source_query_family=query.family, source_query_hash=query.query_hash,
        ))

    sources = official.merge(pd.concat(totals, ignore_index=True), on=PLAYER_KEYS, validate="one_to_many")
    average = sources.observed_minutes / sources.observed_games
    full_exposure = (
        sources.observed_games.gt(0)
        & sources.observed_games.mod(1).eq(0)
        & sources.observed_games.eq(sources.expected_games)
        & sources.observed_minutes.gt(0)
        & average.sub(sources.expected_minutes_per_game).abs().le(0.05 + 1e-9)
    )
    long = sources.loc[full_exposure].melt(
        id_vars=[*PLAYER_KEYS, "observed_games", "expected_games", "observed_minutes", "expected_minutes_per_game",
                 "source_query_family", "source_query_hash"],
        value_vars=["fg3a", "fga"], var_name="attempts_column", value_name="total_attempts",
    )
    groups = [*PLAYER_KEYS, "attempts_column"]
    long["source_zero"] = long.total_attempts.eq(0).fillna(False)
    proved = long[long.groupby(groups, observed=True).source_zero.transform("all")]
    one_source = proved.sort_values("source_query_family").drop_duplicates(groups)
    result = candidates.merge(one_source, on=groups, validate="many_to_one").assign(value=0)
    return result[evidence].sort_values(key_columns).reset_index(drop=True)
