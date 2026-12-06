"""Build league-wide, full-season player queries without making requests."""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from dataclasses import dataclass, field
from datetime import date

from ..seasons import GAME_PHASES, PROFILE_SEASONS


PROFILE_PHASES = GAME_PHASES[:1]
TRACKING = ("SpeedDistance", "Rebounding", "Possessions", "CatchShoot", "PullUpShot",
            "Defense", "Drives", "Passing", "ElbowTouch", "PostTouch", "PaintTouch", "Efficiency")
DEFENSE = ("Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft", "Less Than 10Ft", "Greater Than 15Ft")
CORE = (("base_pg", "Base", "PerGame"), ("base_p100", "Base", "Per100Possessions"),
        ("advanced", "Advanced", "PerGame"), ("scoring", "Scoring", "PerGame"),
        ("usage", "Usage", "PerGame"), ("defense", "Defense", "PerGame"), ("misc", "Misc", "PerGame"))
SHOT_BUCKETS = (
    ("all", {}), ("very_tight", {"close_def_dist_range_nullable": "0-2 Feet - Very Tight"}),
    ("tight", {"close_def_dist_range_nullable": "2-4 Feet - Tight"}),
    ("open", {"close_def_dist_range_nullable": "4-6 Feet - Open"}),
    ("wide_open", {"close_def_dist_range_nullable": "6+ Feet - Wide Open"}),
    ("0_dribbles", {"dribble_range_nullable": "0 Dribbles"}),
    ("3_6_dribbles", {"dribble_range_nullable": "3-6 Dribbles"}),
    ("7plus_dribbles", {"dribble_range_nullable": "7+ Dribbles"}),
)
GROUPS = {"core", "tracking", "hustle", "ptdef", "shotloc", "bio", "positions", "ptshot"}


def slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


@dataclass(frozen=True)
class QuerySpec:
    family: str
    prefix: str
    group: str
    season: str
    season_type: str
    endpoint_class: str
    dataset: str
    kwargs: dict
    required: bool = False
    endpoint: str = field(init=False)
    parameters: dict = field(init=False)

    def __post_init__(self):
        module = importlib.import_module("nba_api.stats.endpoints." + self.endpoint_class.lower())
        instance = getattr(module, self.endpoint_class)(**self.kwargs, get_request=False)

        # Use the endpoint and parameter names resolved by the NBA SDK.
        object.__setattr__(self, "endpoint", instance.endpoint)
        object.__setattr__(self, "parameters", dict(instance.parameters))

    @property
    def query_hash(self) -> str:
        payload = {"endpoint": self.endpoint, "parameters": self.parameters, "dataset": self.dataset}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def as_dict(self) -> dict:
        return {"family": self.family, "prefix": self.prefix, "group": self.group,
                "season": self.season, "season_type": self.season_type,
                "endpoint": self.endpoint, "endpoint_class": self.endpoint_class,
                "dataset": self.dataset, "parameters": self.parameters,
                "required": self.required, "query_hash": self.query_hash}


def validate_seasons(seasons, *, today: date | None = None) -> dict:
    """Use a conservative July-1 completion boundary; callers may inject today."""
    today = today or date.today()
    if not seasons or len(seasons) != len(set(seasons)):
        raise ValueError("Provide distinct NBA seasons")

    completed = {}
    for season in seasons:
        if not isinstance(season, str) or not re.fullmatch(r"\d{4}-\d{2}", season):
            raise ValueError(f"Invalid NBA season: {season}")
        year = int(season[:4])
        if season[-2:] != f"{(year + 1) % 100:02d}":
            raise ValueError(f"Invalid consecutive-year season: {season}")
        completed[season] = today >= date(year + 1, 7, 1)
        if not completed[season]:
            raise ValueError(f"Season {season} is not completed as of {today}")

    return completed


def build_queries(seasons=PROFILE_SEASONS, season_types=PROFILE_PHASES,
                  families=None) -> list[QuerySpec]:
    """Return full query specs; constructing this plan makes no API calls."""
    if not season_types or len(season_types) != len(set(season_types)) or set(season_types) - set(GAME_PHASES):
        raise ValueError("season_types must contain distinct Regular Season and/or Playoffs")

    if isinstance(families, str):
        families = [families]
    selected = None if families is None else {part for value in families for part in value.split(",") if part}
    if selected is not None and not selected:
        raise ValueError("families cannot be empty")

    queries = []
    for season in seasons:
        for phase in season_types:
            common = {"season": season, "season_type_all_star": phase}

            def add(family, prefix, group, endpoint, dataset, kwargs, required=False):
                take = selected is None or family in selected or group in selected or "all" in selected
                if take:
                    queries.append(QuerySpec(family, prefix, group, season, phase, endpoint, dataset, kwargs, required))

            # Core box-score, advanced and usage statistics.
            for prefix, measure, mode in CORE:
                add(prefix, prefix, "core", "LeagueDashPlayerStats", "LeagueDashPlayerStats", dict(common,
                    last_n_games=0, measure_type_detailed_defense=measure, per_mode_detailed=mode,
                    month=0, opponent_team_id=0, pace_adjust="N", period=0, plus_minus="N", rank="N",
                    date_from_nullable="", date_to_nullable="", league_id_nullable="00"), True)

            # Player tracking, hustle and shot defense.
            for measure in TRACKING:
                prefix = "track_" + slug(measure)
                add(prefix, prefix, "tracking", "LeagueDashPtStats", "LeagueDashPtStats", dict(common,
                    last_n_games=0, month=0, opponent_team_id=0, per_mode_simple="PerGame",
                    player_or_team="Player", pt_measure_type=measure, date_from_nullable="",
                    date_to_nullable="", league_id_nullable="00"))

            add("hustle", "hustle", "hustle", "LeagueHustleStatsPlayer", "HustleStatsPlayer", dict(common,
                per_mode_time="PerGame", date_from_nullable="", date_to_nullable="", league_id_nullable="00"))

            for category in DEFENSE:
                prefix = "ptdef_" + slug(category)
                add(prefix, prefix, "ptdef", "LeagueDashPtDefend", "LeagueDashPTDefend", dict(common,
                    defense_category=category, league_id="00", per_mode_simple="PerGame",
                    date_from_nullable="", date_to_nullable=""))

            # Shooting zones, player measurements and position membership.
            add("shotloc", "shotloc", "shotloc", "LeagueDashPlayerShotLocations", "ShotLocations", dict(common,
                distance_range="By Zone", last_n_games=0, measure_type_simple="Base", month=0,
                opponent_team_id=0, pace_adjust="N", per_mode_detailed="PerGame", period=0,
                plus_minus="N", rank="N", date_from_nullable="", date_to_nullable="", league_id_nullable="00"))
            add("bio", "bio", "bio", "LeagueDashPlayerBioStats", "LeagueDashPlayerBioStats", dict(common,
                league_id="00", per_mode_simple="PerGame", date_from_nullable="", date_to_nullable=""))

            for position in ("G", "F", "C"):
                add("position_" + position.lower(), "POSITION_" + position, "positions",
                    "LeagueDashPlayerStats", "LeagueDashPlayerStats", dict(common,
                        last_n_games=0, measure_type_detailed_defense="Base", month=0, opponent_team_id=0,
                        pace_adjust="N", per_mode_detailed="Totals", period=0, plus_minus="N", rank="N",
                        player_position_abbreviation_nullable=position, league_id_nullable="00"))

            # Shot tracking split by defender distance and dribbles.
            for name, filters in SHOT_BUCKETS:
                add("ptshot_" + name, "ptshot_" + name, "ptshot", "LeagueDashPlayerPtShot", "LeagueDashPTShots",
                    dict(common, league_id="00", per_mode_simple="PerGame", date_from_nullable="",
                         date_to_nullable="", **filters))

    if not queries:
        raise ValueError("No known endpoint families were selected")
    if selected is not None:
        matched = GROUPS | {q.family for q in queries} | {"all"}
        if selected - matched:
            raise ValueError(f"Unknown endpoint families: {sorted(selected - matched)}")

    return queries


def correct_feature_descriptor(info: dict) -> dict:
    """Apply audited unit corrections to a copy of current or legacy metadata.

    Original NBA metric names and exposure columns remain unchanged, allowing
    old raw manifests to be interpreted correctly without rewriting them.
    """
    corrected = dict(info)
    family = str(info.get("family", "")).lower()
    metric = str(info.get("metric", "")).upper()

    if family == "advanced" and metric in {
            "SP_WORK_OFF_RATING", "SP_WORK_DEF_RATING", "SP_WORK_NET_RATING"}:
        corrected.update(kind="rate", unit="points_per_100_possessions")
    elif family == "advanced" and metric == "SP_WORK_PACE":
        corrected.update(kind="rate", unit="possessions_per_48_minutes")
    elif family == "track_drives" and metric == "DRIVE_PTS_PCT":
        corrected.update(kind="rate", unit="points_per_drive")
    elif (family, metric) in {
            ("track_elbowtouch", "ELBOW_TOUCH_PTS_PCT"),
            ("track_posttouch", "POST_TOUCH_PTS_PCT"),
            ("track_painttouch", "PAINT_TOUCH_PTS_PCT")}:
        corrected.update(kind="rate", unit="points_per_touch")

    return corrected


def feature_descriptor(query: QuerySpec, metric: str, columns) -> dict:
    """Conservative source-unit metadata; never infer ratio bounds from values."""
    source_metric = metric
    metric = metric.upper()
    per_mode = query.parameters.get("PerMode", "source_api_scale")

    if query.group == "positions":
        return {"family": query.family, "endpoint": query.endpoint, "metric": source_metric,
                "per_mode": per_mode, "kind": "position", "unit": "binary",
                "exposure_games_column": "base_pg_GP", "exposure_minutes_column": "base_pg_MIN",
                "exposure_minutes_formula": "games_times_minutes"}

    # Prefer exposure from the same endpoint when comparable.
    own_games = "GP" if "GP" in columns else "G" if "G" in columns else None
    games = query.prefix + "_" + own_games if own_games else "base_pg_GP"
    own_minutes = "MIN" in columns and per_mode in {"PerGame", "Totals"}
    minutes = query.prefix + "_MIN" if own_minutes else "base_pg_MIN"
    formula = "minutes_total" if own_minutes and (per_mode == "Totals" or query.prefix == "usage") else "games_times_minutes"

    # Assign units using the source metric and aggregation mode.
    kind, unit = "statistic", "source_api_scale"
    if metric in {"GP", "G", "TEAM_COUNT", "POSS", "MIN"}:
        kind = "exposure"
        unit = {"GP": "games", "G": "games", "TEAM_COUNT": "teams", "POSS": "possessions", "MIN": "minutes_per_game" if per_mode == "PerGame" else "source_api_scale"}[metric]
    elif metric in {"AGE", "PLAYER_HEIGHT_INCHES", "PLAYER_WEIGHT"}:
        kind, unit = "physical", {"AGE": "years", "PLAYER_HEIGHT_INCHES": "inches", "PLAYER_WEIGHT": "pounds"}[metric]
    elif query.group == "ptdef" and metric in {"PLUSMINUS", "PCT_PLUSMINUS"}:
        kind, unit = "signed_delta", "fraction_difference"
    elif metric in {"TM_TOV_PCT", "E_TOV_PCT"} and query.prefix == "advanced":
        kind, unit = "percentage", "percent"
    elif metric == "AST_RATIO" and query.prefix == "advanced":
        kind, unit = "rate", "per_100_plays"
    elif metric in {"OFF_RATING", "DEF_RATING", "NET_RATING", "E_OFF_RATING", "E_DEF_RATING", "E_NET_RATING",
                    "SP_WORK_OFF_RATING", "SP_WORK_DEF_RATING", "SP_WORK_NET_RATING"}:
        kind, unit = "rate", "points_per_100_possessions"
    elif metric in {"PACE", "E_PACE", "SP_WORK_PACE"}:
        kind, unit = "rate", "possessions_per_48_minutes"
    elif metric == "PACE_PER40":
        kind, unit = "rate", "possessions_per_40_minutes"
    elif metric == "PIE":
        kind, unit = "rate", "impact_ratio"
    elif metric in {"PLUS_MINUS", "PLUSMINUS"}:
        kind, unit = "signed_delta", "points_per_game" if per_mode == "PerGame" else "source_api_scale"
    elif metric in {"DEF_WS", "DEF_WS_RAW"}:
        kind, unit = "rate", "defensive_win_shares_per_game"
    elif "PCT" in metric or metric in {"FREQ", "FGA_FREQUENCY", "FG2A_FREQUENCY", "FG3A_FREQUENCY"}:
        kind, unit = "percentage", "fraction"
    elif metric in {"AVG_SPEED", "AVG_SPEED_OFF", "AVG_SPEED_DEF"}:
        kind, unit = "rate", "mph"
    elif metric.startswith("AVG_DRIB_PER_"):
        kind, unit = "rate", "dribbles_per_touch"
    elif metric.startswith("AVG_SEC_PER_"):
        kind, unit = "rate", "seconds_per_touch"
    elif metric.startswith("PTS_PER_") and "TOUCH" in metric:
        kind, unit = "rate", "points_per_touch"
    elif metric.startswith("AVG_"):
        kind, unit = "rate", "source_api_scale"
    elif metric in {"AST_TO", "PPP"}:
        kind, unit = "rate", "assists_per_turnover" if metric == "AST_TO" else "points_per_possession"
    elif query.prefix in {"advanced", "scoring"} and metric in {"FGM", "FGA"}:
        kind, unit = "count", "count"  # These NBA columns are totals despite PerGame.
    elif per_mode == "PerGame":
        kind, unit = "count", "per_game"
    elif per_mode == "Per100Possessions":
        kind, unit = "rate", "per_100_possessions"
    elif per_mode == "Totals":
        kind, unit = "count", "count"

    return correct_feature_descriptor({"family": query.family, "endpoint": query.endpoint, "metric": source_metric,
            "per_mode": per_mode, "kind": kind, "unit": unit,
            "exposure_games_column": games, "exposure_minutes_column": minutes,
            "exposure_minutes_formula": formula,
            "units_note": "Raw NBA aggregate; no percentage averaging, range clipping or imputation applied."})
