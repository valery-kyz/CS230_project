"""Download exact 5-vs-5 stints from NBA rotation and play-by-play data."""
from __future__ import annotations

import argparse
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import gamerotation, leaguegamefinder, playbyplayv3
from nba_api.stats.library.http import NBAStatsHTTP

ROOT = Path(__file__).resolve().parents[1]
STINTS_OUTPUT = ROOT / "data/raw/stints"


DEFAULT_SEASONS = ["2023-24", "2024-25", "2025-26"]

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
        # Fail on HTTP errors even when the response contains valid JSON.
        response.raise_for_status()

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


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse Retry-After seconds or an HTTP date; ignore invalid values."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, retry_at.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def retry_call(fn, *, attempts: int = 6, base_sleep: float = 2.0):
    """Retry transient failures with fresh sessions and bounded backoff."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    if not math.isfinite(base_sleep) or base_sleep < 0:
        raise ValueError("base_sleep must be finite and nonnegative")

    retryable_http_statuses = {408, 425, 429, 500, 502, 503, 504}
    backoff = min(base_sleep, 60.0)
    for attempt in range(attempts):
        # This also installs response tracking for game discovery. A timeout
        # must not inherit status or Retry-After from the previous attempt.
        _last_response.clear()
        try:
            with _make_session() as session:
                NBAStatsHTTP.set_session(session)
                return fn()
        except Exception as exc:
            status = _last_response.get("status")
            body = _last_response.get("body") or getattr(exc, "doc", None)

            # Retry temporary server/gateway errors and rate limiting, while
            # failing promptly for permanent client errors such as 403 or 404.
            no_retry = (
                status is not None
                and 400 <= status < 600
                and status not in retryable_http_statuses
            )
            if no_retry:
                LOG.warning("Request failed HTTP %d (not retrying): %s", status, body or exc)
                raise

            if attempt == attempts - 1:
                raise

            sleep_s = min(60.0, backoff + random.uniform(0.0, 0.8))
            # The server's valid wait is a minimum, even if it exceeds the
            # local backoff cap. Invalid headers must not break collection.
            retry_after = _retry_after_seconds(_last_response.get("retry_after"))
            if retry_after is not None:
                sleep_s = max(sleep_s, retry_after)
            LOG.warning(
                "Request attempt %d/%d failed (%s)%s. Retrying after %.1fs",
                attempt + 1,
                attempts,
                exc,
                f" — HTTP {status}, body: {body!r}" if (status or body) else "",
                sleep_s,
            )
            time.sleep(sleep_s)
            backoff = min(60.0, backoff * 2)


def normalize_game_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Use one calendar-date dtype for old timestamp and new string metadata."""
    if "game_date" not in df:
        return df
    result = df.copy()
    dates = pd.to_datetime(result["game_date"], format="mixed", errors="raise")
    if dates.isna().any():
        raise ValueError("Missing game_date in downloaded game metadata")
    result["game_date"] = dates.dt.normalize()
    return result


def safe_write_parquet(df: pd.DataFrame, path: Path) -> None:
    # Also covers box-score appends: baseline dates may be strings, while new
    # rows inherit timestamps from the canonical games master. Do not mutate
    # caller-owned frames or raw endpoint cache schemas without game_date.
    df = normalize_game_dates(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def normalize_game_id(value) -> str:
    # NBA IDs are ten digits; pandas sometimes reads numeric IDs as floats.
    if value is None or pd.isna(value):
        raise ValueError("Missing game ID")
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text.isdigit() or len(text) > 10:
        raise ValueError(f"Invalid game ID: {value}")
    return text.zfill(10)


def get_games_for_season(
    season: str,
    season_type: str,
    request_delay: float,
    timeout: int = 120,
) -> list[GameMeta]:
    LOG.info("Fetching game list: %s / %s", season, season_type)

    def _request():
        return leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
            timeout=timeout,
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
    timeout: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    season_dir = raw_dir / game.season.replace("/", "-")
    home_path = season_dir / f"{game.game_id}_rotation_home.parquet"
    away_path = season_dir / f"{game.game_id}_rotation_away.parquet"

    if home_path.exists() and away_path.exists():
        return orient_rotations(
            pd.read_parquet(home_path), pd.read_parquet(away_path),
            game.home_team_id, game.away_team_id,
        )

    def _request():
        endpoint = gamerotation.GameRotation(
            game_id=game.game_id,
            league_id="00",
            timeout=timeout,
        )
        return (
            endpoint.home_team.get_data_frame(),
            endpoint.away_team.get_data_frame(),
        )

    home_df, away_df = retry_call(_request)
    time.sleep(request_delay)

    safe_write_parquet(home_df, home_path)
    safe_write_parquet(away_df, away_path)
    return orient_rotations(home_df, away_df, game.home_team_id, game.away_team_id)


def orient_rotations(home: pd.DataFrame, away: pd.DataFrame, home_team_id: int,
                     away_team_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match rotation frames to canonical teams, including neutral-site games.

    A few NBA responses label the two result sets opposite to the game metadata.
    TEAM_ID, rather than the endpoint's result-set name, determines orientation.
    Cached response files retain their original content.
    """
    if home.empty or away.empty:
        return home, away
    home_ids = set(pd.to_numeric(home["TEAM_ID"], errors="raise").astype(int))
    away_ids = set(pd.to_numeric(away["TEAM_ID"], errors="raise").astype(int))
    if home_ids == {int(home_team_id)} and away_ids == {int(away_team_id)}:
        return home, away
    if home_ids == {int(away_team_id)} and away_ids == {int(home_team_id)}:
        return away, home
    raise ValueError("Rotation team IDs do not match the game's home and away teams")


def fetch_pbp(
    game: GameMeta,
    raw_dir: Path,
    request_delay: float,
    timeout: int = 120,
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
            timeout=timeout,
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


def scoring_events(pbp: pd.DataFrame, *, home_team_id: int | None = None,
                   away_team_id: int | None = None) -> tuple[pd.DataFrame, int, int]:
    """
    Reconstruct scoring from the latest made-shot and free-throw records.

    Cumulative snapshots can be stale at period boundaries or temporarily out
    of order after a replay/and-one edit. Counting explicit plays avoids turning
    a scoreboard recovery into points. NBA edits to shotValue (e.g. 3 to 2)
    are applied at the original scoring play, not at the later correction time.
    Snapshot-only inputs retain a correction-aware fallback for older sources.

    Returns columns:
      elapsed_tenths, action_number, home_delta, away_delta
    plus final home/away scores.
    """
    if pbp.empty:
        return pd.DataFrame(), 0, 0

    required = {"clock", "period"}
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

    x = x.sort_values(["elapsed_tenths", "actionNumber"], kind="stable").reset_index(drop=True)

    action = x.get("actionType", pd.Series("", index=x.index)).fillna("").astype(str).str.lower()
    scoring_plays = action.isin(["made shot", "free throw"])
    if scoring_plays.any():
        events = []
        for index, row in x.loc[scoring_plays].iterrows():
            kind = action.loc[index]
            description = str(row.get("description", "")).strip().upper()
            result = str(row.get("shotResult", "")).strip().lower()
            if kind == "free throw":
                if description.startswith("MISS ") or result in {"missed", "miss"}:
                    continue
                points = 1
            else:
                value = pd.to_numeric(row.get("shotValue"), errors="coerce")
                if pd.isna(value):
                    # Older response variants omit shotValue but retain the
                    # shot description; modern NBA responses provide it.
                    points = 3 if "3PT" in description else 2
                elif value in (2, 3):
                    points = int(value)
                else:
                    raise ValueError(f"Invalid made-shot value {value!r}")
            if home_team_id is not None and away_team_id is not None:
                team_id = pd.to_numeric(row.get("teamId"), errors="coerce")
                if team_id == int(home_team_id):
                    home = True
                elif team_id == int(away_team_id):
                    home = False
                else:
                    raise ValueError("Scoring play team ID is absent or does not match the game")
            else:
                location = str(row.get("location", "")).lower()
                if location not in {"h", "v"}:
                    raise ValueError("Scoring play requires canonical team IDs or an h/v location")
                home = location == "h"
            events.append({
                "elapsed_tenths": int(row.elapsed_tenths),
                "action_number": int(row.actionNumber),
                "home_delta": points if home else 0,
                "away_delta": 0 if home else points,
            })
        out = pd.DataFrame(events, columns=["elapsed_tenths", "action_number", "home_delta", "away_delta"])
        out.attrs["scoring_method"] = "explicit_made_shots_and_free_throws"
        return out, int(out.home_delta.sum()), int(out.away_delta.sum())

    if not {"scoreHome", "scoreAway"} <= set(x):
        raise ValueError("PBP has neither scoring plays nor cumulative score snapshots")
    x["scoreHome_num"] = pd.to_numeric(x["scoreHome"], errors="coerce")
    x["scoreAway_num"] = pd.to_numeric(x["scoreAway"], errors="coerce")

    last_h = 0
    last_a = 0
    events = []

    for row in x.itertuples(index=False):
        h = row.scoreHome_num
        a = row.scoreAway_num

        if str(getattr(row, "actionType", "")).lower() == "period":
            # Administrative period snapshots can repeat an old quarter's
            # score. They do not create or remove scoring events.
            continue
        new_h = last_h if pd.isna(h) else int(h)
        new_a = last_a if pd.isna(a) else int(a)

        dh = new_h - last_h
        da = new_a - last_a

        for field, delta in (("home_delta", dh), ("away_delta", da)):
            if delta > 0:
                events.append({"elapsed_tenths": int(row.elapsed_tenths),
                               "action_number": int(row.actionNumber),
                               "home_delta": 0, "away_delta": 0, field: int(delta)})
            elif delta < 0:
                # Attribute a correction to earlier scoring instead of
                # manufacturing a negative basket in a later lineup. Prefer
                # a 3-point make for a one-point 3-to-2 correction.
                amount = int(-delta)
                candidates = list(reversed(range(len(events))))
                if amount == 1:
                    candidates.sort(key=lambda i: events[i][field] != 3)
                for i in candidates:
                    taken = min(amount, events[i][field])
                    events[i][field] -= taken
                    amount -= taken
                    if not amount:
                        break
                if amount:
                    raise ValueError("Score correction exceeds previously recorded points")

        if not pd.isna(h):
            last_h = new_h
        if not pd.isna(a):
            last_a = new_a

    out = pd.DataFrame(events, columns=["elapsed_tenths", "action_number", "home_delta", "away_delta"])
    out = out.loc[out.home_delta.gt(0) | out.away_delta.gt(0)].reset_index(drop=True)
    out.attrs["scoring_method"] = "corrected_score_snapshot_fallback"
    return out, int(last_h), int(last_a)


def attach_scores(intervals: pd.DataFrame, pbp: pd.DataFrame, *,
                  home_team_id: int | None = None,
                  away_team_id: int | None = None) -> tuple[pd.DataFrame, dict]:
    if intervals.empty:
        return intervals, {
            "pbp_final_home": 0,
            "pbp_final_away": 0,
            "stint_home_points": 0,
            "stint_away_points": 0,
        }

    events, final_h, final_a = scoring_events(pbp, home_team_id=home_team_id, away_team_id=away_team_id)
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
        "scoring_method": events.attrs.get("scoring_method", "unknown"),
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


def start_score_context(stints: pd.DataFrame, pbp: pd.DataFrame, *,
                        home_team_id: int, away_team_id: int) -> pd.DataFrame:
    """Reconstruct clock and cleaned score at each source interval's start.

    All cached scoring plays contribute, including those in rotation gaps.
    This never sums only the retained/model stints or reads their targets.

    ``attach_scores`` assigns plays exactly at a shared interval boundary to
    the ending interval. Such plays therefore enter the next interval's start
    score. At a first interval or gap start, tied plays belong to that new
    interval and are excluded from its start context. This follows the existing
    retrospective timestamp convention; action-order information at a shared
    clock is not inferred.

    NBA's final edited shot values/corrections reconstruct cleaned history,
    as for the target repair. This is not a replay of the live scoreboard as
    known before a later correction, and no future comeback condition is used.
    """
    required = {"start_tenths", "end_tenths"}
    if not required <= set(stints):
        raise ValueError("Start-score context requires interval start/end tenths")
    starts = pd.to_numeric(stints.start_tenths, errors="coerce").to_numpy(dtype=float)
    ends = pd.to_numeric(stints.end_tenths, errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(starts) & (starts >= 0) & (starts == np.floor(starts))
            & np.isfinite(ends) & (ends > starts) & (ends == np.floor(ends))).all():
        raise ValueError("Start-score context requires valid nonnegative integer intervals")
    starts, ends = starts.astype(np.int64), ends.astype(np.int64)
    events, _, _ = scoring_events(pbp, home_team_id=home_team_id, away_team_id=away_team_id)
    home = np.zeros(len(stints), dtype=np.int64)
    away = np.zeros(len(stints), dtype=np.int64)
    if not events.empty:
        ordered = events.sort_values(["elapsed_tenths", "action_number"], kind="stable")
        times = ordered.elapsed_tenths.to_numpy(dtype=np.int64)
        include_tied_plays = np.isin(starts, ends)
        cutoffs = np.where(include_tied_plays, np.searchsorted(times, starts, side="right"),
                           np.searchsorted(times, starts, side="left"))
        home = np.concatenate(([0], ordered.home_delta.to_numpy(dtype=np.int64).cumsum()))[cutoffs]
        away = np.concatenate(([0], ordered.away_delta.to_numpy(dtype=np.int64).cumsum()))[cutoffs]
    regulation = starts < 28800
    period = np.where(regulation, starts // 7200 + 1, (starts - 28800) // 3000 + 5)
    period_end = np.where(regulation, period * 7200, 28800 + (period - 4) * 3000)
    return pd.DataFrame({
        "start_home_points": home, "start_away_points": away,
        "start_period": period, "start_seconds_remaining": (period_end - starts) / 10.0,
    }, index=stints.index)



def process_game(
    game: GameMeta,
    raw_dir: Path,
    request_delay: float,
    timeout: int = 120,
) -> tuple[pd.DataFrame, dict]:
    home_rot, away_rot = fetch_rotation(game, raw_dir, request_delay, timeout)
    pbp = fetch_pbp(game, raw_dir, request_delay, timeout)

    clean_home = clean_rotation(home_rot)
    clean_away = clean_rotation(away_rot)
    names = player_name_map(clean_home, clean_away)

    intervals = build_lineup_intervals(clean_home, clean_away)
    if intervals.empty:
        raise ValueError("No valid exact 5-vs-5 intervals reconstructed")

    stints, validation = attach_scores(intervals, pbp, home_team_id=game.home_team_id,
                                      away_team_id=game.away_team_id)
    context = start_score_context(stints, pbp, home_team_id=game.home_team_id, away_team_id=game.away_team_id)
    stints = pd.concat([stints, context], axis=1)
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
        combined = normalize_game_dates(pd.concat([old, *new_stints], ignore_index=True))
        combined = combined.drop_duplicates(subset=["stint_id"], keep="last")
        combined = combined.sort_values(
            ["game_date", "game_id", "start_tenths"]
        ).reset_index(drop=True)
        safe_write_parquet(combined, stints_path)

    if new_games:
        old = load_existing(games_path)
        current = pd.DataFrame(new_games)
        combined = normalize_game_dates(pd.concat([old, current], ignore_index=True))
        combined = combined.drop_duplicates(subset=["game_id"], keep="last")
        combined = combined.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        safe_write_parquet(combined, games_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS)
    parser.add_argument("--include-playoffs", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=STINTS_OUTPUT)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--request-delay", type=float, default=.8)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.request_delay < 0 or not math.isfinite(args.request_delay) or args.timeout < 1:
        parser.error("Require nonnegative request delay and positive timeout")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    output, cache = args.output_dir, args.cache_dir or args.output_dir / "cache"
    output.mkdir(parents=True, exist_ok=True)
    sp, gp = output / "nba_5v5_stints.parquet", output / "nba_games.parquet"
    old = load_existing(gp)
    done = set(old.game_id.astype(str)) if len(old) else set()
    games = {}
    for season in args.seasons:
        for phase in (["Regular Season", "Playoffs"] if args.include_playoffs else ["Regular Season"]):
            for game in get_games_for_season(season, phase, args.request_delay, args.timeout):
                games[game.game_id] = game
    ordered = sorted(games.values(), key=lambda g: (g.game_date, g.game_id))
    # Keep the complete discovery result even if collection is interrupted.
    # This makes missing games auditable against the requested season/phase set.
    safe_write_parquet(pd.DataFrame([asdict(game) for game in ordered], columns=list(GameMeta.__annotations__)),
                       output / "discovered_games.parquet")
    failures = []
    for index, game in enumerate(ordered):
        if game.game_id in done:
            continue
        try:
            stints, summary = process_game(game, cache, args.request_delay, args.timeout)
            save_master_incrementally([stints], [summary], sp, gp)
            done.add(game.game_id)
            LOG.info("%d/%d %s: %d stints, score match=%s", index+1, len(ordered), game.game_id, len(stints), summary["score_matches"])
        except Exception as error:
            LOG.error("%s: %s", game.game_id, error)
            failures.append(dict(game_id=game.game_id, error=str(error)))
    pd.DataFrame(failures, columns=["game_id", "error"]).to_csv(output / "failures.csv", index=False)
    if failures:
        raise SystemExit(f"{len(failures)} games failed; rerun to retry them")


if __name__ == "__main__":
    main()
