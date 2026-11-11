"""Download player minutes, points and starting positions for completed games."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv3

from .stints import ROOT, normalize_game_id, retry_call, safe_write_parquet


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
    keys = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in raw}
    columns = {}
    for source, target in {"gameId": "game_id", "teamId": "team_id", "personId": "player_id",
                           "minutes": "minutes_raw", "points": "pts", "position": "starter_position"}.items():
        key = source.lower()
        if key not in keys:
            raise ValueError(f"BoxScoreTraditionalV3 missing {source}")
        columns[keys[key]] = target
    out = raw[list(columns)].rename(columns=columns).copy()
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
    home, away = int(game.home_team_id), int(game.away_team_id)
    if home == away or not out.team_id.isin([home, away]).all():
        raise ValueError("Box-score teams disagree with game metadata")
    out["is_home"] = out.team_id.eq(home)
    out["opponent_team_id"] = np.where(out.is_home, away, home)
    for name in ("season", "season_type", "game_date"):
        out[name] = getattr(game, name)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-file", type=Path, default=ROOT / "data/raw/stints/nba_games.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/boxscores")
    parser.add_argument("--request-delay", type=float, default=.8)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.request_delay) or args.request_delay < 0 or args.timeout < 1:
        parser.error("Require nonnegative request delay and positive timeout")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    games = pd.read_parquet(args.games_file).copy()
    games["game_id"] = games.game_id.map(normalize_game_id)
    if games.game_id.duplicated().any():
        raise ValueError("Duplicate game metadata")
    games = games.sort_values(["game_date", "game_id"])
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    master = output / "player_game_stats.parquet"
    meta = output / "player_game_games.parquet"
    players = pd.read_parquet(master) if master.exists() else pd.DataFrame()
    complete = pd.read_parquet(meta) if meta.exists() else pd.DataFrame()
    done = set(complete.game_id.astype(str)) if len(complete) else set()
    failures = []
    for game in games.itertuples(index=False):
        if game.game_id in done and not args.refresh_cache:
            continue
        path = output / "cache" / game.season / f"{game.game_id}_boxscore_traditional.parquet"
        try:
            if path.exists() and not args.refresh_cache:
                raw = pd.read_parquet(path)
            else:
                raw = retry_call(lambda: boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game.game_id, timeout=args.timeout).player_stats.get_data_frame())
                time.sleep(args.request_delay)
                normalize(raw, game)
                safe_write_parquet(raw, path)
            rows = normalize(raw, game)
            if len(players):
                players = players.loc[~players.game_id.eq(game.game_id)]
            players = pd.concat([players, rows], ignore_index=True)
            if len(complete):
                complete = complete.loc[~complete.game_id.eq(game.game_id)]
            complete = pd.concat([complete, pd.DataFrame([game._asdict()])], ignore_index=True)
            safe_write_parquet(players, master)
            safe_write_parquet(complete, meta)
            logging.info("%s: %d active players", game.game_id, len(rows))
        except Exception as error:
            logging.error("%s: %s", game.game_id, error)
            failures.append(dict(game_id=game.game_id, error=str(error)))
    pd.DataFrame(failures, columns=["game_id", "error"]).to_csv(output / "failures.csv", index=False)
    if failures:
        raise SystemExit(f"{len(failures)} games failed; rerun to retry them")


if __name__ == "__main__":
    main()
