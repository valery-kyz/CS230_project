#!/usr/bin/env python3
"""
Collect exact NBA 5-vs-5 lineup stints for multiple seasons.

Default seasons:
    2021-22, 2022-23, 2023-24, 2024-25, 2025-26

Data sources (via nba_api):
    - LeagueGameFinder: game IDs / dates / home-away teams
    - GameRotation: player in/out intervals (tenths of elapsed seconds)
    - PlayByPlayV3: score changes

Outputs:
    <output_dir>/nba_5v5_stints.parquet
    <output_dir>/nba_games.parquet
    <output_dir>/failures.csv
    <output_dir>/raw/<season>/<game_id>_rotation_{home,away}.parquet
    <output_dir>/raw/<season>/<game_id>_pbp.parquet

Important:
- This script stores RAW API responses per game so interrupted runs are resumable.
- Only valid intervals with exactly 5 home and 5 away players are retained.
- Lineup player IDs are sorted so lineup ordering is permutation-invariant.
- Scoring events exactly on a rotation boundary are assigned to the stint ending
  at that boundary. This is usually appropriate because substitutions commonly
  occur at the dead-ball clock after a scoring event, but a small number of
  edge cases (e.g. substitutions between free throws at the same clock) can be
  ambiguous in clock-only rotation data.
- This produces stint-level points and duration. It intentionally does NOT
  invent possession counts. Exact possession reconstruction is a separate step.

Example:
    python collect_nba_stints.py

    python collect_nba_stints.py \
        --seasons 2021-22 2022-23 2023-24 2024-25 2025-26 \
        --output-dir nba_stints \
        --request-delay 0.8

    # Include playoffs too:
    python collect_nba_stints.py --include-playoffs
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import gamerotation, leaguegamefinder, playbyplayv3
from nba_api.stats.library.http import NBAStatsHTTP


DEFAULT_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

LOG = logging.getLogger("nba_stints")

# The library's STATS_HEADERS already has a proper browser User-Agent/Referer;
# add the two stats-specific headers that some endpoints (e.g. GameRotation) require.
NBAStatsHTTP.headers["x-nba-stats-origin"] = "stats"
NBAStatsHTTP.headers["x-nba-stats-token"] = "true"

# Mutable container so the session hook can write back to retry_call.
_last_response: dict = {}


def _make_session() -> "requests.Session":
    import requests
    session = requests.Session()

    def _capture(response, *args, **kwargs):
        _last_response["status"] = response.status_code
        _last_response["retry_after"] = response.headers.get("Retry-After")
        _last_response["body"] = response.text[:300]

    session.hooks["response"].append(_capture)
    return session


@dataclass(frozen=True)
class GameMeta:
    game_id: str
    season: str
    season_type: str
    game_date: str
    home_team_id: int
    home_team_abbr: str
    away_team_id: int
    away_team_abbr: str


def retry_call(fn, *, attempts: int = 6, base_sleep: float = 2.0):
    """Retry NBA Stats requests with exponential backoff + jitter."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            # _last_response is populated by the session hook before any exception.
            status = _last_response.get("status")
            body = _last_response.get("body") or getattr(exc, "doc", None)

            # 500 = missing/broken data; 4xx except 429 = client error — neither improves on retry.
            # 503 (overloaded) and 429 (rate-limited) are the only status codes worth retrying.
            no_retry = (
                status is not None
                and status != 429
                and status != 503
                and (400 <= status < 600)
            )
            if no_retry:
                LOG.warning("Request failed HTTP %d (not retrying): %s", status, body or exc)
                raise

            if attempt == attempts - 1:
                raise

            # Honour Retry-After header if the server sent one.
            retry_after = _last_response.get("retry_after")
            if retry_after is not None:
                try:
                    sleep_s = float(retry_after)
                except ValueError:
                    sleep_s = base_sleep * (2 ** attempt) + random.uniform(0.0, 0.8)
            else:
                sleep_s = base_sleep * (2 ** attempt) + random.uniform(0.0, 0.8)
            LOG.warning(
                "Request failed (%s)%s. Retrying after %.1fs",
                exc,
                f" — HTTP {status}, body: {body!r}" if (status or body) else "",
                sleep_s,
            )
            time.sleep(sleep_s)
    raise last_exc  # pragma: no cover


def safe_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def normalize_game_id(value) -> str:
    # NBA IDs are 10 digits and may be read as integers by pandas.
    return str(value).strip().zfill(10)


def get_games_for_season(
    season: str,
    season_type: str,
    request_delay: float,
) -> list[GameMeta]:
    LOG.info("Fetching game list: %s / %s", season, season_type)

    def _request():
        return leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
            timeout=60,
        ).league_game_finder_results.get_data_frame()

    df = retry_call(_request)
    time.sleep(request_delay)

    if df.empty:
        LOG.warning("No games found for %s / %s", season, season_type)
        return []

    df["GAME_ID"] = df["GAME_ID"].map(normalize_game_id)

    games: list[GameMeta] = []
    for game_id, g in df.groupby("GAME_ID", sort=False):
        # LeagueGameFinder normally returns one row per team, hence 2 rows/game.
        if len(g) < 2:
            LOG.warning("Skipping %s: only %d team row(s)", game_id, len(g))
            continue

        # "vs." = home, "@" = away; neutral-site rows use "vs" (no dot) for both
        # teams, so we pick whichever row sorts first as "home" in that edge case.
        matchup = g["MATCHUP"].astype(str)
        home = g[matchup.str.contains(r"\bvs\.?", regex=True, na=False)]
        away = g[matchup.str.contains("@", regex=False, na=False)]

        if home.empty and away.empty:
            pass  # falls through to the existing skip-warning below
        elif home.empty or away.empty:
            # Neutral-site: both rows contain "vs" — assign by sort order.
            sorted_g = g.sort_values("TEAM_ABBREVIATION")
            home = sorted_g.iloc[[0]]
            away = sorted_g.iloc[[1]]

        if home.empty or away.empty:
            LOG.warning("Skipping %s: cannot infer home/away from MATCHUP", game_id)
            continue

        h = home.iloc[0]
        a = away.iloc[0]
        games.append(
            GameMeta(
                game_id=game_id,
                season=season,
                season_type=season_type,
                game_date=str(h["GAME_DATE"]),
                home_team_id=int(h["TEAM_ID"]),
                home_team_abbr=str(h["TEAM_ABBREVIATION"]),
                away_team_id=int(a["TEAM_ID"]),
                away_team_abbr=str(a["TEAM_ABBREVIATION"]),
            )
        )

    # LeagueGameFinder can occasionally include duplicates; GameMeta IDs are enough.
    seen = set()
    unique = []
    for g in games:
        key = (g.game_id, g.season_type)
        if key not in seen:
            seen.add(key)
            unique.append(g)
    return unique


def fetch_rotation(
    game: GameMeta,
    raw_dir: Path,
    request_delay: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    season_dir = raw_dir / game.season.replace("/", "-")
    home_path = season_dir / f"{game.game_id}_rotation_home.parquet"
    away_path = season_dir / f"{game.game_id}_rotation_away.parquet"

    if home_path.exists() and away_path.exists():
        return pd.read_parquet(home_path), pd.read_parquet(away_path)

    def _request():
        endpoint = gamerotation.GameRotation(
            game_id=game.game_id,
            league_id="00",
            timeout=60,
        )
        return (
            endpoint.home_team.get_data_frame(),
            endpoint.away_team.get_data_frame(),
        )

    home_df, away_df = retry_call(_request)
    time.sleep(request_delay)

    safe_write_parquet(home_df, home_path)
    safe_write_parquet(away_df, away_path)
    return home_df, away_df


def fetch_pbp(
    game: GameMeta,
    raw_dir: Path,
    request_delay: float,
) -> pd.DataFrame:
    season_dir = raw_dir / game.season.replace("/", "-")
    path = season_dir / f"{game.game_id}_pbp.parquet"

    if path.exists():
        return pd.read_parquet(path)

    def _request():
        endpoint = playbyplayv3.PlayByPlayV3(
            game_id=game.game_id,
            start_period=0,
            end_period=0,
            timeout=60,
        )
        return endpoint.play_by_play.get_data_frame()

    df = retry_call(_request)
    time.sleep(request_delay)
    safe_write_parquet(df, path)
    return df


_CLOCK_RE = re.compile(r"PT(?P<m>\d+)M(?P<s>[0-9.]+)S")


def pbp_elapsed_tenths(period: int, clock: str) -> int:
    """
    Convert PlayByPlayV3 clock to elapsed game time in tenths of a second.

    NBA:
      periods 1-4: 12 minutes (720 sec)
      periods 5+:  5 minutes (300 sec)
    """
    m = _CLOCK_RE.fullmatch(str(clock))
    if not m:
        raise ValueError(f"Unexpected PBP clock: {clock!r}")

    remaining = int(m.group("m")) * 60 + float(m.group("s"))
    if period <= 4:
        elapsed_seconds = (period - 1) * 720 + (720 - remaining)
    else:
        elapsed_seconds = 4 * 720 + (period - 5) * 300 + (300 - remaining)
    return int(round(elapsed_seconds * 10))


def clean_rotation(df: pd.DataFrame) -> pd.DataFrame:
    needed = {
        "TEAM_ID", "PERSON_ID", "PLAYER_FIRST", "PLAYER_LAST",
        "IN_TIME_REAL", "OUT_TIME_REAL"
    }
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"GameRotation missing columns: {sorted(missing)}")

    out = df.copy()
    for c in ["TEAM_ID", "PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["TEAM_ID", "PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL"])
    out = out[out["OUT_TIME_REAL"] > out["IN_TIME_REAL"]].copy()
    out["TEAM_ID"] = out["TEAM_ID"].astype("int64")
    out["PERSON_ID"] = out["PERSON_ID"].astype("int64")
    out["IN_TIME_REAL"] = out["IN_TIME_REAL"].astype("int64")
    out["OUT_TIME_REAL"] = out["OUT_TIME_REAL"].astype("int64")
    out["PLAYER_NAME"] = (
        out["PLAYER_FIRST"].fillna("").astype(str).str.strip()
        + " "
        + out["PLAYER_LAST"].fillna("").astype(str).str.strip()
    ).str.strip()
    return out


def active_players_at(stints: pd.DataFrame, t_mid: float) -> tuple[int, ...]:
    active = stints[
        (stints["IN_TIME_REAL"] <= t_mid)
        & (stints["OUT_TIME_REAL"] > t_mid)
    ]["PERSON_ID"].drop_duplicates().astype(int).tolist()
    return tuple(sorted(active))


def player_name_map(*dfs: pd.DataFrame) -> dict[int, str]:
    result: dict[int, str] = {}
    for df in dfs:
        for row in df[["PERSON_ID", "PLAYER_NAME"]].drop_duplicates().itertuples(index=False):
            result[int(row.PERSON_ID)] = str(row.PLAYER_NAME)
    return result


def build_lineup_intervals(
    home_rot: pd.DataFrame,
    away_rot: pd.DataFrame,
) -> pd.DataFrame:
    home = clean_rotation(home_rot)
    away = clean_rotation(away_rot)

    boundaries = sorted(
        set(home["IN_TIME_REAL"].tolist())
        | set(home["OUT_TIME_REAL"].tolist())
        | set(away["IN_TIME_REAL"].tolist())
        | set(away["OUT_TIME_REAL"].tolist())
    )

    if len(boundaries) < 2:
        return pd.DataFrame()

    rows = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        mid = (start + end) / 2.0
        hp = active_players_at(home, mid)
        ap = active_players_at(away, mid)

        # Exact 5-vs-5 only. Invalid intervals are discarded rather than guessed.
        if len(hp) != 5 or len(ap) != 5:
            continue

        rows.append({
            "start_tenths": int(start),
            "end_tenths": int(end),
            "home_lineup": hp,
            "away_lineup": ap,
        })

    if not rows:
        return pd.DataFrame()

    # Merge adjacent intervals if the exact same 10 players are still on court.
    merged = [rows[0].copy()]
    for row in rows[1:]:
        prev = merged[-1]
        if (
            prev["end_tenths"] == row["start_tenths"]
            and prev["home_lineup"] == row["home_lineup"]
            and prev["away_lineup"] == row["away_lineup"]
        ):
            prev["end_tenths"] = row["end_tenths"]
        else:
            merged.append(row.copy())

    return pd.DataFrame(merged)


def scoring_events(pbp: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """
    Convert PBP cumulative score snapshots into score increments.

    Returns columns:
      elapsed_tenths, action_number, home_delta, away_delta
    plus final home/away scores.
    """
    if pbp.empty:
        return pd.DataFrame(), 0, 0

    required = {"clock", "period", "scoreHome", "scoreAway"}
    missing = required - set(pbp.columns)
    if missing:
        raise ValueError(f"PlayByPlayV3 missing columns: {sorted(missing)}")

    x = pbp.copy()
    x["period"] = pd.to_numeric(x["period"], errors="coerce")
    x = x.dropna(subset=["period", "clock"]).copy()
    x["period"] = x["period"].astype(int)
    x["elapsed_tenths"] = [
        pbp_elapsed_tenths(p, c) for p, c in zip(x["period"], x["clock"])
    ]

    if "actionNumber" not in x.columns:
        x["actionNumber"] = np.arange(len(x))
    x["actionNumber"] = pd.to_numeric(x["actionNumber"], errors="coerce").fillna(0).astype(int)

    x["scoreHome_num"] = pd.to_numeric(x["scoreHome"], errors="coerce")
    x["scoreAway_num"] = pd.to_numeric(x["scoreAway"], errors="coerce")

    # Preserve action order. Missing score snapshots mean "score unchanged".
    x = x.sort_values(["elapsed_tenths", "actionNumber"], kind="stable").reset_index(drop=True)

    last_h = 0
    last_a = 0
    events = []

    for row in x.itertuples(index=False):
        h = row.scoreHome_num
        a = row.scoreAway_num

        # Some actions omit the score. Only update from explicit snapshots.
        new_h = last_h if pd.isna(h) else int(h)
        new_a = last_a if pd.isna(a) else int(a)

        dh = new_h - last_h
        da = new_a - last_a

        # Ignore impossible negative deltas caused by malformed/retroactively
        # corrected PBP rows; the final validation will expose discrepancies.
        if dh >= 0 and da >= 0 and (dh > 0 or da > 0):
            events.append({
                "elapsed_tenths": int(row.elapsed_tenths),
                "action_number": int(row.actionNumber),
                "home_delta": int(dh),
                "away_delta": int(da),
            })

        if not pd.isna(h):
            last_h = new_h
        if not pd.isna(a):
            last_a = new_a

    return pd.DataFrame(events), int(last_h), int(last_a)


def attach_scores(intervals: pd.DataFrame, pbp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if intervals.empty:
        return intervals, {
            "pbp_final_home": 0,
            "pbp_final_away": 0,
            "stint_home_points": 0,
            "stint_away_points": 0,
        }

    events, final_h, final_a = scoring_events(pbp)
    out = intervals.copy()
    out["home_points"] = 0
    out["away_points"] = 0

    ends = out["end_tenths"].to_numpy()

    if not events.empty:
        for ev in events.itertuples(index=False):
            t = int(ev.elapsed_tenths)

            # Boundary convention:
            # event at t == end belongs to the stint ending at t.
            idx = int(np.searchsorted(ends, t, side="left"))
            if idx >= len(out):
                idx = len(out) - 1

            start = int(out.iloc[idx]["start_tenths"])
            end = int(out.iloc[idx]["end_tenths"])

            # A malformed/gap interval should never silently get the score.
            if not (start <= t <= end):
                continue

            out.iat[idx, out.columns.get_loc("home_points")] += int(ev.home_delta)
            out.iat[idx, out.columns.get_loc("away_points")] += int(ev.away_delta)

    out["point_diff_home"] = out["home_points"] - out["away_points"]
    out["duration_seconds"] = (out["end_tenths"] - out["start_tenths"]) / 10.0
    out["duration_minutes"] = out["duration_seconds"] / 60.0

    validation = {
        "pbp_final_home": final_h,
        "pbp_final_away": final_a,
        "stint_home_points": int(out["home_points"].sum()),
        "stint_away_points": int(out["away_points"].sum()),
    }
    validation["score_matches"] = (
        validation["pbp_final_home"] == validation["stint_home_points"]
        and validation["pbp_final_away"] == validation["stint_away_points"]
    )
    return out, validation


def expand_lineup_columns(
    stints: pd.DataFrame,
    names: dict[int, str],
) -> pd.DataFrame:
    out = stints.copy()

    for side in ("home", "away"):
        lineups = out[f"{side}_lineup"].tolist()
        for i in range(5):
            out[f"{side}_player_{i+1}_id"] = [int(x[i]) for x in lineups]
            out[f"{side}_player_{i+1}_name"] = [
                names.get(int(x[i]), "") for x in lineups
            ]

    return out.drop(columns=["home_lineup", "away_lineup"])


def process_game(
    game: GameMeta,
    raw_dir: Path,
    request_delay: float,
) -> tuple[pd.DataFrame, dict]:
    home_rot, away_rot = fetch_rotation(game, raw_dir, request_delay)
    pbp = fetch_pbp(game, raw_dir, request_delay)

    clean_home = clean_rotation(home_rot)
    clean_away = clean_rotation(away_rot)
    names = player_name_map(clean_home, clean_away)

    intervals = build_lineup_intervals(clean_home, clean_away)
    if intervals.empty:
        raise ValueError("No valid exact 5-vs-5 intervals reconstructed")

    stints, validation = attach_scores(intervals, pbp)
    stints = expand_lineup_columns(stints, names)

    stints.insert(0, "game_id", game.game_id)
    stints.insert(1, "season", game.season)
    stints.insert(2, "season_type", game.season_type)
    stints.insert(3, "game_date", game.game_date)
    stints.insert(4, "home_team_id", game.home_team_id)
    stints.insert(5, "home_team_abbr", game.home_team_abbr)
    stints.insert(6, "away_team_id", game.away_team_id)
    stints.insert(7, "away_team_abbr", game.away_team_abbr)

    # Stable within-game stint ID.
    stints.insert(
        8,
        "stint_id",
        [f"{game.game_id}_{i:03d}" for i in range(len(stints))]
    )

    summary = {
        "game_id": game.game_id,
        "season": game.season,
        "season_type": game.season_type,
        "game_date": game.game_date,
        "home_team_id": game.home_team_id,
        "home_team_abbr": game.home_team_abbr,
        "away_team_id": game.away_team_id,
        "away_team_abbr": game.away_team_abbr,
        "num_valid_stints": len(stints),
        "valid_stint_seconds": float(stints["duration_seconds"].sum()),
        **validation,
    }
    return stints, summary


def load_existing(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def save_master_incrementally(
    new_stints: list[pd.DataFrame],
    new_games: list[dict],
    stints_path: Path,
    games_path: Path,
) -> None:
    if new_stints:
        old = load_existing(stints_path)
        combined = pd.concat([old, *new_stints], ignore_index=True)
        combined = combined.drop_duplicates(subset=["stint_id"], keep="last")
        combined = combined.sort_values(
            ["game_date", "game_id", "start_tenths"]
        ).reset_index(drop=True)
        safe_write_parquet(combined, stints_path)

    if new_games:
        old = load_existing(games_path)
        current = pd.DataFrame(new_games)
        combined = pd.concat([old, current], ignore_index=True)
        combined = combined.drop_duplicates(subset=["game_id"], keep="last")
        combined = combined.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        safe_write_parquet(combined, games_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=DEFAULT_SEASONS,
        help="NBA seasons, e.g. 2021-22 2022-23 ...",
    )
    parser.add_argument(
        "--output-dir",
        default="nba_stints",
        help="Directory for raw cache and final datasets.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.8,
        help="Sleep after each successful NBA Stats API request.",
    )
    parser.add_argument(
        "--include-playoffs",
        action="store_true",
        help="Also collect playoff games.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Write master parquet files after this many processed games.",
    )
    parser.add_argument(
        "--limit-games",
        type=int,
        default=None,
        help="Useful for testing, e.g. --limit-games 3",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    stints_path = output_dir / "nba_5v5_stints.parquet"
    games_path = output_dir / "nba_games.parquet"
    failures_path = output_dir / "failures.csv"

    existing_games = load_existing(games_path)
    done_game_ids = (
        set(existing_games["game_id"].astype(str))
        if not existing_games.empty and "game_id" in existing_games
        else set()
    )

    season_types = ["Regular Season"]
    if args.include_playoffs:
        season_types.append("Playoffs")

    all_games: list[GameMeta] = []
    for season in args.seasons:
        for season_type in season_types:
            all_games.extend(
                get_games_for_season(season, season_type, args.request_delay)
            )

    # Unique and chronologically sorted.
    dedup = {}
    for g in all_games:
        dedup[g.game_id] = g
    all_games = sorted(dedup.values(), key=lambda g: (g.game_date, g.game_id))

    if args.limit_games is not None:
        all_games = all_games[: args.limit_games]

    LOG.info("Games discovered: %d", len(all_games))
    LOG.info("Already completed: %d", len(done_game_ids))

    batch_stints: list[pd.DataFrame] = []
    batch_games: list[dict] = []
    failures: list[dict] = []

    processed_since_checkpoint = 0

    for idx, game in enumerate(all_games, start=1):
        if game.game_id in done_game_ids:
            continue

        LOG.info(
            "[%d/%d] %s %s @ %s (%s)",
            idx,
            len(all_games),
            game.game_id,
            game.away_team_abbr,
            game.home_team_abbr,
            game.game_date,
        )

        # Fresh session per game prevents stale cookies from causing empty responses.
        _last_response.clear()
        NBAStatsHTTP.set_session(_make_session())

        try:
            stints, summary = process_game(game, raw_dir, args.request_delay)
            batch_stints.append(stints)
            batch_games.append(summary)
            done_game_ids.add(game.game_id)

            if not summary["score_matches"]:
                LOG.warning(
                    "%s score validation mismatch: PBP %d-%d, stints %d-%d",
                    game.game_id,
                    summary["pbp_final_home"],
                    summary["pbp_final_away"],
                    summary["stint_home_points"],
                    summary["stint_away_points"],
                )

        except Exception as exc:
            LOG.exception("Failed game %s", game.game_id)
            failures.append({
                "game_id": game.game_id,
                "season": game.season,
                "season_type": game.season_type,
                "game_date": game.game_date,
                "http_status": _last_response.get("status", ""),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        processed_since_checkpoint += 1
        if processed_since_checkpoint >= args.checkpoint_every:
            save_master_incrementally(
                batch_stints, batch_games, stints_path, games_path
            )
            batch_stints.clear()
            batch_games.clear()
            processed_since_checkpoint = 0

            if failures:
                old_failures = (
                    pd.read_csv(failures_path)
                    if failures_path.exists()
                    else pd.DataFrame()
                )
                merged_failures = pd.concat(
                    [old_failures, pd.DataFrame(failures)], ignore_index=True
                ).drop_duplicates(subset=["game_id"], keep="last")
                merged_failures.to_csv(failures_path, index=False)
                failures.clear()

    save_master_incrementally(batch_stints, batch_games, stints_path, games_path)

    if failures:
        old_failures = (
            pd.read_csv(failures_path)
            if failures_path.exists()
            else pd.DataFrame()
        )
        merged_failures = pd.concat(
            [old_failures, pd.DataFrame(failures)], ignore_index=True
        ).drop_duplicates(subset=["game_id"], keep="last")
        merged_failures.to_csv(failures_path, index=False)

    final_stints = load_existing(stints_path)
    final_games = load_existing(games_path)

    LOG.info("Done.")
    LOG.info("Games stored: %d", len(final_games))
    LOG.info("5-vs-5 stints stored: %d", len(final_stints))
    LOG.info("Stints file: %s", stints_path.resolve())
    LOG.info("Games file: %s", games_path.resolve())


if __name__ == "__main__":
    main()
