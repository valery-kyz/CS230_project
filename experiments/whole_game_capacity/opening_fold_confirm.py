"""Score the locked opening-fold winner once the prospective whole-date block is complete."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.data.game_ids import normalize_game_id
from nba_lineup_demo.data.prepare import TABLES, _build_cohort, _source_exclusions
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import score
from ..whole_game_teammate_pre_norm.forward import RAW, build_panel
from . import teammate_projection_model  # Register the fitted nonlinear projection layers.
from .opening_fold_data import ROOT


HERE = Path(__file__).resolve().parent


class Pending(Exception):
    """The audited snapshot does not yet cover the full confirmation period."""


def read_games(raw, table, season, phase):
    path = raw / TABLES[table][0]
    if not path.is_file():
        raise Pending(f"Missing game data in {path.name}")
    frame = pd.read_parquet(path)
    frame = frame.loc[frame.season.eq(season) & frame.season_type.eq(phase)].copy()
    frame["game_date"] = pd.to_datetime(frame.game_date).dt.strftime("%Y-%m-%d")
    frame["game_id"] = frame.game_id.map(normalize_game_id)
    if frame.game_date.isna().any():
        raise ValueError(f"Missing game dates in {table}")
    return frame


def confirmed_cohort(raw, rule):
    season, phase = rule["season"], rule["season_type"]
    start, target = rule["start_inclusive"], rule["whole_dates_until_at_least_games"]
    status_path = raw / "game_collection_status.json"
    if not status_path.is_file():
        raise Pending("Awaiting schedule-verified snapshot coverage")
    status = json.loads(status_path.read_text())
    if (status["season"], status["season_type"]) != (season, phase):
        raise ValueError("Raw snapshot season or phase differs from the selection")
    first, last = status["game_dates"]
    if last < start:
        raise Pending(f"Audited completed games end on {last}; the confirmation block starts on {start}")
    if (first > start or status["status"] != "complete"
            or status["validation"].get("daily_counts_agree_with_nba_schedule") is not True):
        raise Pending("Awaiting complete schedule-verified dates from the start of the block")

    discovery = read_games(raw, "discovery", season, phase)
    audited = discovery[discovery.game_date.between(first, last)]
    if audited.game_id.duplicated().any() or len(audited) != status["games"]:
        raise Pending("Discovery and audited schedule counts differ")
    discovered = audited[audited.game_date >= start]
    if len(discovered) < target:
        raise Pending(f"{len(discovered)} scheduled games verified through {last}; at least {target} required")

    tables = {"discovery": discovered}
    for table in ("canonical", "box_games", "players", "stints"):
        frame = read_games(raw, table, season, phase)
        tables[table] = frame[frame.game_date.between(start, last)]
    documented = _source_exclusions(raw)
    games, excluded, gaps = _build_cohort(tables, documented)
    if len(games) < target:
        raise Pending(f"{len(games)} eligible completed games verified through {last}; at least {target} required")

    # _build_cohort orders by date and game ID. Include all eligible games that day.
    end = games[target - 1][0]["game_date"]
    reported = status["validation"].get("excluded_games", [])
    accounted = set(documented) | {normalize_game_id(item["game_id"] if isinstance(item, dict) else item)
                                   for item in reported}
    gaps += [item for item in excluded if item["game_id"] not in accounted]
    if any(item["game_date"] <= end for item in gaps):
        raise Pending(f"Game data or source exclusion records are incomplete on or before {end}")
    expected = set(discovered.loc[discovered.game_date <= end, "game_id"])
    for table, frame in tables.items():
        if set(frame.loc[frame.game_date <= end, "game_id"]) - expected:
            raise Pending(f"{table} contains games missing from discovery through {end}")
    return [game for game in games if game[0]["game_date"] <= end]


def confirm(record, raw=RAW):
    pinned = [HERE / rel for rel in record["files_relative_to_experiment"]]
    for path, digest in zip(pinned, record["files_relative_to_experiment"].values(), strict=True):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"File differs from the selection lock: {path}")
    models = [path for path in pinned if path.name == "model.keras"]
    data_dir, = {path.parent for path in pinned if path.name == "preprocessing.json"}
    if data_dir / "manifest.json" not in pinned:
        raise ValueError("The input manifest is missing from the selection lock")
    decision = record["decision"]
    ensemble = decision == "average member home-win probabilities"
    if (len(models) != (2 if ensemble else 1)
            or not ensemble and decision not in {"base_logit", "total_logit", "logit"}):
        raise ValueError("Unexpected checkpoint count or decision rule")

    games = confirmed_cohort(raw, record["confirmation"])
    profile_path = raw / TABLES["profiles"][0]
    if not profile_path.is_file():
        raise Pending("Previous-season player profiles are missing")
    profiles = pd.read_parquet(profile_path)
    profiles = profiles.loc[profiles.season.eq("2025-26") & profiles.season_type.eq("Regular Season")]
    if profiles.empty:
        raise Pending("Previous-season player profiles are missing")
    data, coverage = build_panel(data_dir, games, profiles.set_index("player_id", verify_integrity=True))
    logits = []
    for path in models:
        model = keras.saving.load_model(path, compile=False)
        outputs = score(model, data, ATTENTION_INPUTS)
        logits.append(np.asarray(outputs["logit" if ensemble else decision], dtype=np.float64))
    logits = np.stack(logits)
    home = np.exp(-np.logaddexp(0, -logits)).mean(axis=0) > 0.5
    truth = data["home_win"].astype(bool)
    member_loss = np.logaddexp(0, np.where(truth, -logits, logits))
    losses = np.log(len(logits)) - np.logaddexp.reduce(-member_loss, axis=0)
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite confirmation loss")
    return {
        "status": "scored", "architecture": record["architecture"], "games": len(games),
        "first_date": games[0][0]["game_date"], "last_date": games[-1][0]["game_date"],
        "ordered_game_ids_sha256": sha256("\n".join(data["game_id"]).encode()).hexdigest(),
        "correct": int((home == truth).sum()), "accuracy": float((home == truth).mean()),
        "win_log_loss": float(losses.mean()), "profile_minute_coverage": float(coverage),
    }


if __name__ == "__main__":
    selection = ROOT / "selection.json"
    try:
        if not selection.is_file():
            raise Pending("Awaiting a locked architecture from the three opening folds")
        result = confirm(json.loads(selection.read_text()))
    except Pending as pending:
        result = {"status": "pending", "reason": str(pending)}
    print(json.dumps(result, indent=2, allow_nan=False))
