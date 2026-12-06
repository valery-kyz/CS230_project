"""Download player minutes, points and starting positions for completed games."""
from __future__ import annotations

import logging
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv3

from ..data.game_ids import normalize_game_id
from .stints import load_existing, retry_call, safe_write_parquet


LOG = logging.getLogger(__name__)


def minutes_seconds(value):
    """NBA V3 ISO durations, MM:SS, or numeric minutes; keep subsecond exposure."""
    if value is None or pd.isna(value) or str(value).strip() == "":
        return 0.

    text = str(value).strip()
    if text.upper().startswith("PT"):
        match = re.fullmatch(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", text, re.I)
        if match is None or not any(match.groups()):
            raise ValueError(f"Invalid minutes: {value}")
        h, m, s = [float(v or 0) for v in match.groups()]
        return 3600*h + 60*m + s

    if ":" in text:
        parts = [float(v) for v in text.split(":")]
        if len(parts) != 2:
            raise ValueError(f"Invalid minutes: {value}")
        return parts[0]*60 + parts[1]

    return float(text)*60


def normalize(raw, game):
    """Validate the two complete team box scores against independently parsed PBP."""
    # Map NBA endpoint fields to the local box-score schema.
    keys = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in raw}
    columns = {}
    for source, target in {"gameId": "game_id", "teamId": "team_id", "personId": "player_id",
                           "minutes": "minutes_raw", "points": "pts", "position": "starter_position"}.items():
        key = source.lower()
        if key not in keys:
            raise ValueError(f"BoxScoreTraditionalV3 missing {source}")
        columns[keys[key]] = target

    out = raw[list(columns)].rename(columns=columns).copy()

    # Validate game, team and player identifiers.
    out["game_id"] = out.game_id.map(normalize_game_id)
    if not out.game_id.eq(str(game.game_id)).all():
        raise ValueError("Box-score game ID mismatch")
    for name in ("team_id", "player_id"):
        values = pd.to_numeric(out[name], errors="raise").to_numpy(float)
        if not (np.isfinite(values) & (values > 0) & (values == values.astype(np.int64))).all():
            raise ValueError(f"Invalid {name}")
        out[name] = values.astype(np.int64)
    if out.player_id.duplicated().any():
        raise ValueError("Duplicate player in box score")

    # Parse minutes and points before recording participation.
    seconds = out.minutes_raw.map(minutes_seconds).to_numpy(float)
    points = pd.to_numeric(out.pts, errors="coerce").to_numpy(float)
    playing = seconds > 0
    if not (np.isfinite(seconds) & (seconds >= 0)).all():
        raise ValueError("Invalid player minutes")
    if not (np.isfinite(points[playing]) & (points[playing] >= 0) & (points[playing] == np.floor(points[playing]))).all():
        raise ValueError("Invalid player points")
    if np.any((~playing) & np.isfinite(points) & (points != 0)):
        raise ValueError("Zero-minute player has nonzero points")

    # Keep zero-minute roster entries: their starting role can still be needed
    # for a subsecond rotation that rounded to zero in the box score.
    out["minutes_seconds"], out["minutes"] = seconds, seconds/60
    out["pts"] = np.where(np.isfinite(points), points, 0).astype(np.int64)
    out["starter_position"] = out.starter_position.fillna("").astype(str)
    out["is_starter"] = out.starter_position.str.strip().ne("")

    # Attach team orientation and game metadata.
    home, away = int(game.home_team_id), int(game.away_team_id)
    if home == away or not out.team_id.isin([home, away]).all():
        raise ValueError("Box-score teams disagree with game metadata")
    out["is_home"] = out.team_id.eq(home)
    out["opponent_team_id"] = np.where(out.is_home, away, home)
    for name in ("season", "season_type", "game_date"):
        out[name] = getattr(game, name)

    # Reconcile roster minutes and points, including overtime.
    periods = []
    for team, field in ((home, "pbp_final_home"), (away, "pbp_final_away")):
        rows = out.loc[out.team_id.eq(team)]
        if rows.minutes.gt(0).sum() < 5 or int(rows.pts.sum()) != int(getattr(game, field)):
            raise ValueError("Incomplete roster or points disagree with play-by-play")

        team_minutes = rows.minutes.sum()
        overtime = int(round((team_minutes-240)/25))
        if overtime < 0 or abs(team_minutes-(240+25*overtime)) > .25:
            raise ValueError("Team minutes do not cover a complete game")
        periods.append(overtime)
    if periods[0] != periods[1]:
        raise ValueError("Teams disagree on overtime duration")

    return out.reset_index(drop=True)


def collect(raw_dir: Path, *, request_delay: float = .8, timeout: int = 120) -> int:
    """Write official box scores for each acquired canonical game."""
    raw_dir = Path(raw_dir)
    games = load_existing(raw_dir / "stints/nba_games.parquet")
    if games.empty:
        raise ValueError("No canonical games are available for box-score collection")
    games["game_id"] = games.game_id.map(normalize_game_id)
    if games.game_id.duplicated().any():
        raise ValueError("Duplicate canonical game IDs")
    games = games.sort_values(["game_date", "game_id"])

    # Resume games present in both output tables.
    output = raw_dir / "boxscores"
    output.mkdir(parents=True, exist_ok=True)
    master = output / "player_game_stats.parquet"
    meta = output / "player_game_games.parquet"
    players = load_existing(master)
    complete = load_existing(meta)
    for table in (players, complete):
        if not table.empty:
            table["game_id"] = table.game_id.map(normalize_game_id)
    done = set()
    if not players.empty and not complete.empty:
        done = set(complete.game_id) & set(players.game_id)

    failures = []
    for game in games.itertuples(index=False):
        if game.game_id in done:
            continue

        path = output / "cache" / game.season / f"{game.game_id}_boxscore_traditional.parquet"
        try:
            # Reuse a validated cached response when possible.
            rows = None
            if path.exists():
                try:
                    rows = normalize(pd.read_parquet(path), game)
                except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
                    LOG.warning("%s: requesting box score again (%s)", game.game_id, error)

            if rows is None:
                raw = retry_call(
                    lambda: boxscoretraditionalv3.BoxScoreTraditionalV3(
                        game_id=game.game_id, timeout=timeout
                    ).player_stats.get_data_frame()
                )
                time.sleep(request_delay)
                rows = normalize(raw, game)
                safe_write_parquet(raw, path)

            # Replace previous rows for the same game before saving progress.
            if not players.empty:
                players = players.loc[~players.game_id.eq(game.game_id)]
            if not complete.empty:
                complete = complete.loc[~complete.game_id.eq(game.game_id)]
            players = pd.concat([players, rows], ignore_index=True)
            complete = pd.concat([complete, pd.DataFrame([game._asdict()])], ignore_index=True)
            safe_write_parquet(players, master)
            safe_write_parquet(complete, meta)
            LOG.info("%s: %d box-score rows", game.game_id, len(rows))
        except Exception as error:
            LOG.error("%s: %s", game.game_id, error)
            failures.append({"game_id": game.game_id, "error": str(error)})

    pd.DataFrame(failures, columns=["game_id", "error"]).to_csv(output / "failures.csv", index=False)
    return len(failures)
