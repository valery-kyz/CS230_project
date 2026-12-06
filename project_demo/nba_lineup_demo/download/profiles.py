"""Collect previous regular-season player profiles with resumable query caches."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
from pathlib import Path
import random
import re
import tempfile
import time

import numpy as np
import pandas as pd
import requests

from ..seasons import PROFILE_SEASONS
from . import STATS_REQUEST_HEADERS
from .catalog import PROFILE_PHASES, QuerySpec, build_queries, feature_descriptor, validate_seasons


LOG = logging.getLogger(__name__)
ANALYSIS_MODE = "retrospective_same_season_end"
_IDENTITY = re.compile(r"(^|_)(ID|NAME|NICKNAME|ABBREVIATION|COLLEGE|COUNTRY|DRAFT|RANK|RANKING)(_|$)", re.I)
_CATEGORICAL = {"PLAYER_POSITION", "POSITION", "COMMENT", "PLAY_TYPE", "TYPE_GROUPING",
                "TEAM_CITY", "TEAM_SLUG", "PLAYER_SLUG", "SEASON", "SEASON_YEAR", "SEASON_ID"}
_TEAM_RECORD = {"W", "L", "W_PCT", "WIN", "WINS", "LOSS", "LOSSES", "WIN_PCT", "PERCENTILE"}


class CacheError(ValueError):
    pass


class SchemaError(ValueError):
    pass


class CircuitOpenError(RuntimeError):
    pass


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".writing-", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False, default=str)
        stream.write("\n")
    temporary.replace(path)


def _parquet(path: Path, values: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", suffix=".parquet", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        values.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_paths(cache_dir: Path, query: QuerySpec) -> tuple[Path, Path]:
    directory = Path(cache_dir) / query.season / query.season_type.lower().replace(" ", "_")
    stem = query.family + "_" + query.query_hash
    return directory / (stem + ".parquet"), directory / (stem + ".json")


def save_cached(cache_dir: Path, query: QuerySpec, frame: pd.DataFrame, *, provenance: dict | None = None) -> None:
    """Save a raw response; external importers must prove query equivalence."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise CacheError("Cannot checkpoint an empty/non-table endpoint response")

    # Record the exact query and checksum alongside the raw table.
    table, metadata = cache_paths(cache_dir, query)
    _parquet(table, frame)
    _json(metadata, {"query": query.as_dict(), "table_sha256": _digest(table),
          "rows": len(frame), "columns": list(frame),
          "created_at_utc": datetime.now(timezone.utc).isoformat(),
          "provenance": provenance or {"origin": "nba_stats_api", "fresh_download": True}})


def load_cached(cache_dir: Path, query: QuerySpec) -> pd.DataFrame | None:
    table, metadata = cache_paths(cache_dir, query)
    if not table.exists() and not metadata.exists():
        return None
    if not table.is_file() or not metadata.is_file():
        raise CacheError(f"Incomplete cache checkpoint: {table}")

    try:
        saved = json.loads(metadata.read_text())
        expected = query.as_dict()

        # Confirm that the cached table belongs to the requested query.
        if (saved["query"]["query_hash"] != query.query_hash
                or saved["query"]["parameters"] != expected["parameters"]
                or saved["query"]["dataset"] != query.dataset
                or saved["table_sha256"] != _digest(table)):
            raise CacheError(f"Cache provenance/checksum mismatch: {table}")

        values = pd.read_parquet(table)
        if len(values) != saved["rows"] or list(values) != saved["columns"] or values.empty:
            raise CacheError(f"Cache table shape mismatch: {table}")
        return values
    except (KeyError, OSError, json.JSONDecodeError) as error:
        raise CacheError(f"Invalid cache metadata: {metadata}") from error


def retry_after_seconds(error: BaseException, *, now: datetime | None = None) -> float | None:
    response = getattr(error, "response", None)
    value = getattr(response, "headers", {}).get("Retry-After")
    if value is None:
        return None

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            target = parsedate_to_datetime(str(value))
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            return max(0.0, (target - (now or datetime.now(timezone.utc))).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _network_error(error: BaseException) -> bool:
    if isinstance(error, (requests.Timeout, requests.ConnectionError, requests.exceptions.JSONDecodeError)):
        return True
    status = getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(error, requests.HTTPError) and (status == 429 or status is not None and status >= 500)


@dataclass
class CircuitBreaker:
    threshold: int = 2
    failures: int = 0

    @property
    def open(self) -> bool:
        return self.failures >= self.threshold

    def success(self) -> None:
        self.failures = 0

    def failure(self, error: BaseException) -> None:
        if _network_error(error):
            self.failures += 1


def retry_call(operation, *, attempts: int = 2, base_delay: float = 2.0,
               sleep=time.sleep, random_value=random.random):
    """Retry transient transport failures; preserve Retry-After over backoff."""
    if attempts < 1 or base_delay < 0:
        raise ValueError("attempts must be positive and base_delay nonnegative")

    for attempt in range(attempts):
        try:
            return operation()
        except Exception as error:
            if attempt + 1 == attempts or not _network_error(error):
                raise

            retry_after = retry_after_seconds(error)
            backoff = min(30.0, base_delay * 2 ** attempt) + random_value()
            sleep(max(backoff, retry_after or 0))


def extract_table(payload: dict, query: QuerySpec) -> pd.DataFrame:
    """Read the named dataset, including hierarchical shot-location headers."""
    sets = payload.get("resultSets", payload.get("resultSet", []))
    if isinstance(sets, dict):
        sets = [sets]
    if not isinstance(sets, list):
        raise SchemaError("NBA response has no result-set list")

    selected = next((s for s in sets if str(s.get("name", "")).lower() == query.dataset.lower()), None)
    if selected is None and query.group == "shotloc" and len(sets) == 1:
        selected = sets[0]
    if selected is None:
        raise SchemaError(f"Missing {query.dataset}; returned {[s.get('name') for s in sets]}")

    # Flatten shot-location headers into named statistical columns.
    headers, rows = selected.get("headers", []), selected.get("rowSet", [])
    if headers and isinstance(headers[0], dict):
        if query.group != "shotloc" or len(headers) < 2:
            raise SchemaError("Unexpected hierarchical endpoint headers")
        groups = headers[0].get("columnNames", [])
        names = headers[1].get("columnNames", [])
        skip, span = int(headers[0].get("columnsToSkip", 5)), int(headers[0].get("columnSpan", 3))
        flat, metrics = list(names[:skip]), list(names[skip:])
        for group in groups:
            for metric in metrics[:span]:
                clean = re.sub(r"[^A-Za-z0-9]+", "_", str(group)).strip("_").upper()
                flat.append(f"SHOT_{clean}_{metric}")
            metrics = metrics[span:]
        flat += [f"SHOT_EXTRA_{i}_{v}" for i, v in enumerate(metrics)]
        headers = flat

    if not headers or not rows:
        raise SchemaError(f"{query.family} returned an empty dataset")
    result = pd.DataFrame(rows, columns=headers)
    if result.columns.duplicated().any():
        raise SchemaError("Endpoint returned duplicate field names")
    return result


def fetch_query(query: QuerySpec, timeout: float = 15.0, *, session=None) -> pd.DataFrame:
    """Use SDK-resolved NBA parameters with a status-aware requests transport."""
    from nba_api.stats.library.http import NBAStatsHTTP

    client = session if session is not None else requests.Session()
    headers = {**NBAStatsHTTP.headers, **STATS_REQUEST_HEADERS}
    response = client.get(NBAStatsHTTP.base_url.format(endpoint=query.endpoint),
        params=query.parameters, headers=headers, timeout=(min(timeout, 10.0), timeout))
    response.raise_for_status()
    return extract_table(response.json(), query)


def normalize_table(raw: pd.DataFrame, query: QuerySpec, *, row_exclusions: list | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Select proven player aggregates; audit unresolved optional defense rows.

    Traded-player defense rates cannot be reconstructed by averaging team rows.
    Only those ambiguous optional-defense rows are omitted, leaving their family
    metrics missing in the joined player profile. Other query groups stay strict.
    """
    if raw.empty or raw.columns.duplicated().any():
        raise SchemaError("Expected a nonempty table with distinct columns")

    # Identify players using numeric IDs from the endpoint.
    lookup = {re.sub(r"[^A-Za-z0-9]", "", str(c)).upper(): c for c in raw}
    id_column = next((lookup[k] for k in ("PLAYERID", "PERSONID", "CLOSEDEFPERSONID", "CLOSEDEFPLAYERID") if k in lookup), None)
    if id_column is None:
        raise SchemaError("Player endpoint lacks PLAYER_ID/personId; team rows cannot substitute")
    frame = raw.copy()
    ids = pd.to_numeric(frame[id_column], errors="coerce")
    if ids.isna().any() or not np.isfinite(ids).all() or ((ids <= 0) | (ids != np.floor(ids))).any():
        raise SchemaError("Endpoint player IDs must be positive integers")
    frame["_player_key"] = ids.astype(np.int64)
    name_column = next((lookup[k] for k in ("PLAYERNAME", "PLAYER", "NAME") if k in lookup), None)

    # Select a unique all-team aggregate for each traded player when available.
    pieces = []
    for player, group in frame.groupby("_player_key", sort=False):
        group = group.drop_duplicates()
        if len(group) > 1:
            aggregate = pd.Series(False, index=group.index)
            for column in ("TEAM_ID", "PLAYER_LAST_TEAM_ID"):
                if column in group:
                    aggregate |= pd.to_numeric(group[column], errors="coerce").eq(0)
            for column in ("TEAM_ABBREVIATION", "PLAYER_LAST_TEAM_ABBREVIATION"):
                if column in group:
                    aggregate |= group[column].fillna("").astype(str).str.match(r"^(TOT|[2-9]TM)$")

            if aggregate.sum() != 1:
                if query.group == "ptdef" and not query.required:
                    if row_exclusions is not None:
                        team_columns = [column for column in group if "TEAM" in str(column).upper()
                                        and group[column].notna().any()]
                        row_exclusions.append({
                            "season": query.season, "season_type": query.season_type,
                            "family": query.family, "query_hash": query.query_hash,
                            "player_id": int(player),
                            "player_name": str(group[name_column].iloc[0]) if name_column else "",
                            "raw_row_count": len(group),
                            "team_values": {str(column): sorted(group[column].dropna().astype(str).unique().tolist())
                                            for column in team_columns},
                            "reason": "ambiguous_multi_team_rows_no_unique_aggregate",
                            "action": "omit_optional_defense_player_metrics",
                        })
                    continue
                raise SchemaError(f"Ambiguous multi-team rows for player {player}; no unique all-team aggregate")
            group = group.loc[aggregate]
        pieces.append(group.iloc[[0]])

    if not pieces:
        raise SchemaError("Endpoint has no unambiguous player aggregates")
    frame = pd.concat(pieces, ignore_index=True)

    # Build the feature table and retain the source semantics of each metric.
    result = pd.DataFrame({"player_id": frame._player_key.to_numpy(dtype=np.int64)})
    result["player_name"] = frame[name_column].fillna("").astype(str) if name_column else ""
    descriptors, excluded = {}, {}
    if query.group == "positions":
        result[query.prefix] = 1.0
        descriptors[query.prefix] = feature_descriptor(query, query.prefix, raw.columns)
        return result, descriptors, excluded

    for column in raw:
        metric = str(column)
        canonical = re.sub(r"[^A-Za-z0-9]", "", metric).upper()
        metadata = (column in {id_column, name_column} or canonical.endswith(("ID", "NAME", "NICKNAME", "ABBREVIATION"))
                    or canonical in {re.sub(r"[^A-Za-z0-9]", "", c).upper() for c in _CATEGORICAL | _TEAM_RECORD}
                    or "RANK" in canonical or canonical.startswith(("DRAFT", "COLLEGE", "COUNTRY")))
        if (metadata or _IDENTITY.search(metric) or metric in _CATEGORICAL or metric in _TEAM_RECORD
                or metric == "PLAYER_HEIGHT" or "DATE" in metric.upper()):
            excluded[metric] = "Identity, text, date, team record/rank, or redundant height string."
            continue

        values = pd.to_numeric(frame[column], errors="coerce")
        if (frame[column].notna() & values.isna()).any() and canonical != "PLAYERWEIGHT":
            excluded[metric] = "Nonnumerical source field."
            continue

        # A metric with only nulls remains part of the numeric schema. In
        # particular, do not invent AVG_DRIB: use actual AVG_DRIB_PER_TOUCH.
        feature = query.prefix + "_" + metric
        result[feature] = values.to_numpy(dtype=float)
        descriptors[feature] = feature_descriptor(query, metric, raw.columns)

    if not descriptors:
        raise SchemaError("Endpoint has no numerical basketball features")
    return result, descriptors, excluded


def assemble_profiles(tables: list[tuple[QuerySpec, pd.DataFrame]]) -> tuple[pd.DataFrame, dict, dict]:
    """Outer-join phase-local player profiles and preserve every raw metric."""
    return _assemble_normalized_profiles((query, *normalize_table(raw, query)) for query, raw in tables)


def _assemble_normalized_profiles(tables) -> tuple[pd.DataFrame, dict, dict]:
    phases, features, exclusions = {}, {}, {}
    successful_positions = {}

    # Join endpoint tables independently within each season and phase.
    for query, values, descriptions, excluded in tables:
        key = (query.season, query.season_type)
        if key not in phases:
            phases[key] = values[["player_id", "player_name"]].copy()
        current = phases[key]
        names = current.set_index("player_id").player_name
        current = current.drop(columns="player_name").merge(values, on="player_id", how="outer", validate="one_to_one")
        player_names = current.player_name.astype("string")
        current["player_name"] = player_names.mask(player_names.eq("")).fillna(current.player_id.map(names)).fillna("")
        phases[key] = current

        for name, description in descriptions.items():
            if name in features and features[name] != description:
                raise SchemaError(f"Inconsistent feature semantics across phases: {name}")
            features[name] = description
        exclusions[query.family] = excluded
        if query.group == "positions":
            successful_positions.setdefault(key, []).append(query.prefix)

    # Zero-fill position indicators only for successfully collected position queries.
    output = []
    for (season, phase), values in phases.items():
        for name in successful_positions.get((season, phase), []):
            values[name] = values[name].fillna(0.0)
        values.insert(0, "season_type", phase)
        values.insert(0, "season", season)
        output.append(values)

    if not output:
        return pd.DataFrame(columns=["season", "season_type", "player_id", "player_name"]), features, exclusions
    profiles = pd.concat(output, ignore_index=True).sort_values(["season", "season_type", "player_id"]).reset_index(drop=True)
    names = list(features)
    profiles = profiles.reindex(columns=["season", "season_type", "player_id", "player_name"] + names)
    return profiles, features, exclusions


def collect(raw_dir: Path) -> int:
    """Write profiles and return the number of unresolved endpoint queries."""
    seasons, season_types = PROFILE_SEASONS, PROFILE_PHASES
    completed = validate_seasons(seasons)

    output = Path(raw_dir) / "profiles"
    cache = Path(raw_dir) / "cache/profiles"
    queries = build_queries()
    output.mkdir(parents=True, exist_ok=True)

    # Save the query plan before beginning downloads.
    planned = {"analysis_mode": ANALYSIS_MODE, "retrospective": True,
               "feature_timing": "same_season_final", "intended_use": "retrospective_analysis",
               "season_completion": completed, "queries": [q.as_dict() for q in queries]}
    _json(output / "query_catalog.json", planned)

    breaker = CircuitBreaker()
    tables, failures, states, row_exclusions = [], [], [], []
    network_requests = 0
    session = requests.Session()

    def checkpoint(status="collecting"):
        report = {"status": status, "analysis_mode": ANALYSIS_MODE, "retrospective": True,
                  "feature_timing": "same_season_final", "intended_use": "retrospective_analysis",
                  "seasons": list(seasons), "season_types": list(season_types), "season_completion": completed,
                  "offline": False,
                  "planned_queries": len(queries), "attempted_queries": len(states),
                  "successful_queries": len(tables), "network_requests": network_requests,
                  "failure_count": len(failures), "required_failures": sum(f["required"] for f in failures),
                  "circuit_open": breaker.open, "queries": states, "failures": failures,
                  "source_row_exclusion_count": len(row_exclusions), "source_row_exclusions": row_exclusions,
                  "output_dir": str(output), "cache_dir": str(cache)}

        _json(output / "collection_report.json", report)
        _json(output / "failures.json", failures)
        _json(output / "source_row_exclusions.json", row_exclusions)
        return report

    try:
        for query in queries:
            label = {k: query.as_dict()[k] for k in ("season", "season_type", "family", "required", "query_hash")}
            try:
                # Reuse a valid cache or fetch missing data while the network is available.
                try:
                    raw = load_cached(cache, query)
                except CacheError as error:
                    LOG.warning("%s. Requesting the table again.", error)
                    raw = None
                origin = "cache"
                if raw is None:
                    if breaker.open:
                        raise CircuitOpenError("Network circuit is open after repeated unavailable requests; caches remain usable")

                    def request():
                        nonlocal network_requests
                        network_requests += 1
                        return fetch_query(query, session=session)

                    raw = retry_call(request)
                    breaker.success()
                    origin = "network"

                query_exclusions = []
                normalized, descriptions, excluded = normalize_table(raw, query, row_exclusions=query_exclusions)
                if origin == "network":
                    # Validate before committing a cache that future runs trust.
                    save_cached(cache, query, raw)
                    time.sleep(1.25)

                tables.append((query, normalized, descriptions, excluded))
                row_exclusions.extend(query_exclusions)
                states.append({**label, "status": "passed", "origin": origin, "rows": len(raw),
                               "normalized_rows": len(normalized), "excluded_players": len(query_exclusions)})
                LOG.info("%s / %s / %s: %d rows (%s)", query.season, query.season_type, query.family, len(raw), origin)
            except Exception as error:
                breaker.failure(error)
                failure = {**label, "error_type": type(error).__name__, "error": str(error),
                           "http_status": getattr(getattr(error, "response", None), "status_code", None)}
                failures.append(failure)
                states.append({**label, "status": "missing", "error": str(error)})
                LOG.error("%s / %s / %s: %s", query.season, query.season_type, query.family, error)
            checkpoint()
    except BaseException:
        checkpoint("interrupted")
        raise
    finally:
        session.close()

    # Assemble successful profiles and report the collection coverage by season.
    profiles, descriptors, excluded = _assemble_normalized_profiles(tables)
    feature_names = list(descriptors)
    phase_report = []
    for season in seasons:
        for phase in season_types:
            selected = [s for s in states if s["season"] == season and s["season_type"] == phase]
            required = [q for q in queries if q.season == season and q.season_type == phase and q.required]
            success = {s["family"] for s in selected if s["status"] == "passed"}
            planned_families = {q.family for q in queries if q.season == season and q.season_type == phase}
            phase_report.append({"season": season, "season_type": phase,
                "passed_families": sorted(success), "missing_families": [s["family"] for s in selected if s["status"] == "missing"],
                "unattempted_families": sorted(planned_families - {s["family"] for s in selected}),
                "all_families_complete": planned_families <= success,
                "primary_complete": len(required) == 7 and all(q.family in success for q in required)})

    primary_map = {(r["season"], r["season_type"]): r["primary_complete"] for r in phase_report}
    complete_map = {(r["season"], r["season_type"]): r["all_families_complete"] for r in phase_report}
    if not profiles.empty:
        profiles["meta_primary_complete"] = [primary_map[(s, p)] for s, p in zip(profiles.season, profiles.season_type)]
        profiles["meta_profile_complete"] = [complete_map[(s, p)] for s, p in zip(profiles.season, profiles.season_type)]
        excluded_keys = {(row["season"], row["season_type"], row["player_id"]) for row in row_exclusions}
        if excluded_keys:
            affected = [(s, p, player) in excluded_keys for s, p, player in
                        profiles[["season", "season_type", "player_id"]].itertuples(index=False, name=None)]
            profiles.loc[affected, "meta_profile_complete"] = False
        profiles["meta_missing_feature_count"] = profiles[feature_names].replace([np.inf, -np.inf], np.nan).isna().sum(axis=1)

    # Save the profiles and their feature definitions together.
    _parquet(output / "profiles.parquet", profiles)
    manifest = {**{k: planned[k] for k in ("analysis_mode", "retrospective", "feature_timing", "intended_use")},
        "profile_keys": ["season", "season_type", "player_id"],
        "metadata_columns": ["season", "season_type", "player_id", "player_name", "meta_primary_complete", "meta_profile_complete", "meta_missing_feature_count"],
        "metadata_descriptions": {"meta_primary_complete": "All seven core statistical query families collected for this phase.",
            "meta_profile_complete": "All requested endpoint families collected for this phase and no ambiguous defense rows omitted for this player; individual metrics may still be missing."},
        "feature_names": feature_names, "feature_count": len(feature_names), "features": descriptors,
        "families": {q.family: {"family": q.family, "prefix": q.prefix, "group": q.group,
            "endpoint": q.endpoint, "dataset": q.dataset, "required": q.required,
            "per_mode": q.parameters.get("PerMode")} for q in queries},
        "query_provenance": [q.as_dict() for q in queries], "phase_coverage": phase_report,
        "excluded_source_fields": excluded,
        "source_row_exclusion_count": len(row_exclusions), "source_row_exclusions": row_exclusions,
        "source_policy": "Final aggregates for the source season and phase. The demo uses the preceding regular season.",
        "numeric_policy": "Source numeric values, per-game/per-100 modes and exposure are preserved. No imputation, clipping, ratio averaging or preprocessing fitting.",
        "duplicate_player_policy": "Unique all-team totals row when available; exact repeated rows collapse. Ambiguous optional defense player rows are omitted and audited; their metrics stay missing. All other ambiguous player rows reject the query. No team-rate averaging.",
        "season_completion": completed, "profiles_rows": len(profiles)}
    _json(output / "feature_manifest.json", manifest)

    status = "incomplete" if any(f["required"] for f in failures) else "partial_optional" if failures else "complete"
    report = checkpoint(status)
    report.update({"profiles_rows": len(profiles), "features": len(feature_names), "phase_coverage": phase_report})
    _json(output / "collection_report.json", report)
    return len(failures)
