"""Reconstruct a conservative subset of complete possessions from cached NBA events.

Each retained possession follows an observed transfer of control and ends within
one five-on-five stint. The output is partial observed exposure, with unknown
and boundary-spanning possessions left out. Score reconciliation checks the
source extraction and never uses a stint's score to fill missing possessions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR, PLAYER_COLUMNS, check_audit_split_separation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOTS = (ROOT / "data_engineering/cache/stints", ROOT / "project/data/raw_6seasons/stints/cache")
DEFAULT_OUTPUT_DIR = ROOT / "experiments/stints_system_improvements/outputs/possession_data"
EVENT_COLUMNS = ["period", "clock", "actionNumber", "teamId", "personId", "actionType", "subType",
                 "description", "shotResult", "shotValue"]
AUDIT_COLUMNS = ["game_id", "stint_id", "array_index", "season", "home_team_id", "away_team_id",
                 "start_tenths", "end_tenths", "home_points", "away_points", *PLAYER_COLUMNS]
CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")
STANDARD_FREE_THROW = re.compile(r"free throw ([123]) of ([123])")
RETAINED_FOUL_TERMS = ("away from play", "clear path", "flagrant", "transition take", "technical", "defense 3 second")


class Event(NamedTuple):
    period: int
    time: int
    number: int
    team: int
    person: int
    kind: str
    subtype: str
    points: int


class Possession(NamedTuple):
    team: int
    period: int
    start: int
    end: int
    points: int
    closure: str
    players: frozenset[tuple[int, int]]
    scoring_times: tuple[int, ...]


@dataclass
class PendingPossession:
    team: int = -1
    start: int | None = None
    active: bool = False
    points: int = 0
    players: set[tuple[int, int]] = field(default_factory=set)
    scoring_times: list[int] = field(default_factory=list)
    missed: bool = False
    free_throw_next: tuple[int, int, int] | None = None


def _elapsed_tenths(period, clock):
    match = CLOCK.fullmatch(clock)
    limit = 7200 if period <= 4 else 3000
    if match is None or period < 1:
        raise ValueError(f"Invalid period or clock {period}, {clock!r}")
    remaining_seconds = 60 * int(match[1]) + float(match[2])
    if not 0 <= remaining_seconds <= limit / 10:
        raise ValueError(f"Invalid clock {clock!r} in period {period}")
    period_offset = (period - 1) * 7200 if period <= 4 else 28800 + (period - 5) * 3000
    # Match the original stint extraction's elapsed-clock rounding.
    elapsed_seconds = period_offset / 10 + (limit / 10 - remaining_seconds)
    return round(elapsed_seconds * 10)


def _read_events(path, home_id, away_id):
    frame = pd.read_parquet(path, columns=EVENT_COLUMNS)
    teams = {home_id: 0, away_id: 1}
    events = []
    for period, clock, number, team_id, person_id, kind, subtype, description, result, shot_value in frame.itertuples(
        index=False, name=None
    ):
        kind = str(kind or "").lower()
        subtype = str(subtype or "").lower()
        description = str(description or "").strip().upper()
        person = int(person_id or 0)
        team = teams.get(int(team_id or 0), -1)
        if kind in ("rebound", "turnover") and team == -1:
            team = teams.get(person, -1)
        if person in teams:
            person = 0
        points = 0
        if kind == "made shot":
            points = (3 if "3PT" in description else 2) if pd.isna(shot_value) else int(shot_value)
            if team == -1 or points not in (2, 3):
                raise ValueError(f"{path}: invalid made-shot team or point value")
        elif kind == "free throw" and not (
            description.startswith("MISS ") or str(result or "").lower() in {"miss", "missed"}
        ):
            if team == -1:
                raise ValueError(f"{path}: unknown free-throw scoring team")
            points = 1
        period = int(period)
        events.append(Event(period, _elapsed_tenths(period, clock), int(number), team, person, kind, subtype, points))
    # V3 edits can give substitutions a later action number even when displayed
    # at an earlier clock. Clock is primary and action order resolves ties.
    events.sort(key=lambda event: (event.period, event.time, event.number))
    return events


def _free_throw_connections(events):
    """Match standard same-clock and-one trips and identify retaining foul trips."""
    continuations, retained = set(), set()
    clocks = {}
    for index, event in enumerate(events):
        if event.kind in {"made shot", "free throw", "foul", "violation", "jump ball", "turnover"}:
            clocks.setdefault((event.period, event.time), []).append((index, event))
    for group in clocks.values():
        special = any(event.kind == "foul" and any(term in event.subtype for term in RETAINED_FOUL_TERMS)
                      for _, event in group)
        invalid_trip = any(event.kind in {"violation", "jump ball"} for _, event in group)
        previous_shot = None
        for index, event in group:
            if event.kind == "made shot":
                previous_shot = (index, event)
            elif event.kind == "turnover":
                previous_shot = None
            elif event.kind == "free throw":
                if special or invalid_trip or STANDARD_FREE_THROW.fullmatch(event.subtype) is None:
                    retained.add(index)
                elif event.subtype == "free throw 1 of 1" and previous_shot is not None:
                    shot_index, shot = previous_shot
                    if event.team == shot.team and event.person == shot.person and event.person > 0:
                        continuations.add(shot_index)
                    else:
                        # Two discrete events sharing this clock cannot safely
                        # be assigned to a made field goal's continuation.
                        retained.add(index)
                previous_shot = None
    return continuations, retained


def reconstruct(events):
    """Extract completed possessions with explicit, conservative transitions."""
    pending = PendingPossession()
    completed = []
    discarded = Counter()
    continuations, retained_free_throws = _free_throw_connections(events)

    def invalidate(reason):
        nonlocal pending
        discarded[reason] += 1
        pending = PendingPossession()

    def choose_offense(event):
        nonlocal pending
        if event.team not in (0, 1):
            invalidate("unknown_offensive_team")
            return False
        if pending.team != event.team:
            if pending.active:
                invalidate("unexpected_offense")
            pending = PendingPossession(team=event.team)
        pending.active = True
        if event.person > 0:
            pending.players.add((event.team, event.person))
        return True

    def finish(event, closure, next_team=-1):
        nonlocal pending
        if pending.active:
            if pending.start is None:
                discarded["unknown_start"] += 1
            elif pending.start >= event.time:
                discarded["nonpositive_duration"] += 1
            else:
                completed.append(Possession(pending.team, event.period, pending.start, event.time,
                                             pending.points, closure, frozenset(pending.players),
                                             tuple(pending.scoring_times)))
        pending = PendingPossession(team=next_team, start=event.time if next_team != -1 else None)

    def score(event):
        if event.points:
            pending.points += event.points
            pending.scoring_times.append(event.time)

    last_period = 0
    last_turnover = None
    for index, event in enumerate(events):
        if event.period != last_period:
            if pending.active:
                invalidate("missing_period_end")
            pending = PendingPossession()
            last_period = event.period
            last_turnover = None

        if event.kind in {"made shot", "missed shot"}:
            if pending.missed or pending.free_throw_next is not None:
                invalidate("unresolved_shot_or_free_throw")
            if not choose_offense(event):
                continue
            score(event)
            if event.kind == "missed shot":
                pending.missed = True
            elif index in continuations:
                pending.free_throw_next = (1, 1, event.person)
            else:
                finish(event, "made_field_goal", 1 - event.team)
        elif event.kind == "free throw":
            if index in retained_free_throws:
                invalidate("ambiguous_or_possession_retaining_free_throw")
                continue
            attempt, total = map(int, STANDARD_FREE_THROW.fullmatch(event.subtype).groups())
            sequence = (attempt, total, event.person)
            if (attempt > total or (attempt > 1 and pending.free_throw_next != sequence)
                    or (pending.free_throw_next is not None and pending.free_throw_next != sequence)):
                invalidate("unresolved_free_throw_sequence")
                continue
            if pending.missed or not choose_offense(event):
                if pending.missed:
                    invalidate("unresolved_rebound_before_free_throw")
                continue
            score(event)
            if attempt < total:
                pending.free_throw_next = (attempt + 1, total, event.person)
            else:
                pending.free_throw_next = None
                if event.points:
                    finish(event, "made_final_free_throw", 1 - event.team)
                else:
                    pending.missed = True
        elif event.kind == "rebound":
            # Team rebounds reported between free throw attempts do not change
            # possession. Match rebounds only to an unresolved live miss.
            if not pending.missed:
                continue
            if event.team not in (0, 1):
                invalidate("unknown_rebound_team")
                continue
            pending.missed = False
            if event.person > 0:
                pending.players.add((event.team, event.person))
            if event.team != pending.team:
                finish(event, "defensive_rebound", event.team)
        elif event.kind == "turnover":
            key = (event.period, event.time, event.team)
            if key == last_turnover:
                invalidate("repeated_same_clock_turnover")
                continue
            last_turnover = key
            if pending.missed or pending.free_throw_next is not None:
                invalidate("unresolved_play_before_turnover")
            if choose_offense(event):
                finish(event, "turnover", 1 - event.team)
        elif event.kind == "jump ball":
            invalidate("jump_ball_control_unknown")
        elif event.kind == "violation" and event.subtype not in {"delay of game", "kicked ball"}:
            invalidate("ambiguous_violation")
        elif event.kind == "period" and event.subtype == "end":
            if pending.free_throw_next is not None:
                invalidate("unresolved_free_throw_at_period_end")
            else:
                finish(event, "period_end")
    if pending.active:
        invalidate("unfinished_game_end")
    return completed, discarded


def _assign_scores(events, starts, ends):
    expected = np.zeros((len(starts), 2), dtype=np.int16)
    outside = 0
    for event in events:
        if not event.points:
            continue
        index = np.searchsorted(ends, event.time, side="left")
        if index < len(starts) and starts[index] <= event.time:
            expected[index, event.team] += event.points
        else:
            outside += event.points
    return expected, outside


def _process_game(job, caches):
    game_id, game = job
    season, home_id, away_id = game.iloc[0][["season", "home_team_id", "away_team_id"]]
    if (season, game_id) not in caches:
        raise FileNotFoundError(f"Missing cached play-by-play for {season}/{game_id}")
    starts = game.start_tenths.to_numpy()
    ends = game.end_tenths.to_numpy()
    if np.any(starts[1:] < ends[:-1]) or np.any(ends <= starts):
        raise ValueError(f"{game_id}: prepared stint intervals overlap or are invalid")
    events = _read_events(caches[(season, game_id)], home_id, away_id)
    completed, discarded = reconstruct(events)
    expected, outside = _assign_scores(events, starts, ends)
    actual = game[["home_points", "away_points"]].to_numpy()
    reconciled = np.all(expected == actual, axis=1)
    arrays = game.array_index.to_numpy()
    players = game[PLAYER_COLUMNS].to_numpy().reshape(-1, 2, 5)
    accepted = []
    for possession in completed:
        index = np.searchsorted(ends, possession.end, side="left")
        if index == len(starts) or possession.start < starts[index]:
            discarded["crosses_stint_boundary_or_gap"] += 1
        elif any(np.searchsorted(ends, time, side="left") != index for time in possession.scoring_times):
            # The score-at-a-shared-clock convention assigns a scoring play
            # to the previous stint even when the next possession has begun.
            discarded["scoring_at_shared_stint_boundary"] += 1
        elif not reconciled[index]:
            discarded["stint_score_reconciliation_failed"] += 1
        elif any(player not in players[index, team] for team, player in possession.players):
            discarded["active_player_absent_from_stint_lineup"] += 1
        else:
            accepted.append((arrays[index], possession.team == 0, possession.points, possession.start,
                             possession.end, possession.closure, possession.period))
    return accepted, discarded, int(reconciled.sum()), outside, len(completed)


def _cache_index(roots):
    # The six-season project cache takes priority on duplicates.
    return {(path.parent.name, path.stem.removesuffix("_pbp")): path
            for root in roots for path in root.glob("*/*_pbp.parquet")}


def prepare_split(directory, split, output, caches, workers=4):
    audit = pd.read_parquet(directory / f"{split}_audit.parquet", columns=AUDIT_COLUMNS)
    if not np.array_equal(audit.array_index.to_numpy(), np.arange(len(audit))):
        raise ValueError(f"{split}: audit row order differs from stint array order")
    jobs = audit.groupby("game_id", sort=False)
    accepted = []
    discarded = Counter()
    reconciled, outside, complete_game_possessions = 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        process = partial(_process_game, caches=caches)
        for count, result in enumerate(pool.map(process, jobs), start=1):
            game_rows, dropped, scores_matched, points_outside, observed = result
            accepted.extend(game_rows)
            discarded.update(dropped)
            reconciled += scores_matched
            outside += points_outside
            complete_game_possessions += observed
            if count % 500 == 0:
                print(f"{split} {count}/{jobs.ngroups} games, {len(accepted)} accepted possessions", flush=True)
    if not accepted:
        raise ValueError(f"{split}: no confident complete possessions were reconstructed")
    columns = zip(*accepted)
    types = (np.int32, bool, np.int8, np.int32, np.int32, str, np.int8)
    index, home, points, start, end, closure, period = [np.asarray(value, dtype=dtype)
                                                       for value, dtype in zip(columns, types)]
    aggregates = {}
    for side, mask in (("home", home), ("away", ~home)):
        counts = np.bincount(index[mask], minlength=len(audit))
        scored = np.bincount(index[mask], weights=points[mask], minlength=len(audit)).astype(np.int64)
        if np.any(scored > audit[f"{side}_points"].to_numpy()):
            raise ValueError(f"{split}: reconstructed {side} possessions exceed audited points")
        aggregates[f"{side}_possessions"] = counts.astype(np.int16)
        aggregates[f"{side}_possession_points"] = scored.astype(np.int16)

    home_exposure = aggregates["home_possessions"] > 0
    away_exposure = aggregates["away_possessions"] > 0
    point_bins = np.bincount(np.minimum(points, 3), minlength=4)
    summary = dict(split=split, games=jobs.ngroups, stints=len(audit),
                   score_reconciled_stints=reconciled, pbp_points_outside_prepared_stints=outside,
                   confident_completed_game_possessions=complete_game_possessions,
                   retained_possessions=len(index), closures=dict(Counter(closure.tolist())),
                   exclusions=dict(discarded),
                   point_label_counts=dict(zip(("0", "1", "2", "3+"), map(int, point_bins))),
                   stints_with_either_side_observed=int(np.count_nonzero(home_exposure | away_exposure)),
                   stints_with_both_sides_observed=int(np.count_nonzero(home_exposure & away_exposure)))
    for side in ("home", "away"):
        summary[f"{side}_stints_with_possessions"] = int(np.count_nonzero(aggregates[f"{side}_possessions"]))
        summary[f"{side}_retained_possessions"] = int(aggregates[f"{side}_possessions"].sum())
        summary[f"{side}_retained_points"] = int(aggregates[f"{side}_possession_points"].sum())
        summary[f"{side}_audited_points"] = int(audit[f"{side}_points"].sum())
    target = output / f"{split}.npz"
    pending = target.with_suffix(".tmp.npz")
    np.savez_compressed(pending, game_ids=audit.game_id.to_numpy(dtype=str), stint_ids=audit.stint_id.to_numpy(dtype=str),
                        stint_index=index, offense_home=home, points=points, possession_start_tenths=start,
                        possession_end_tenths=end, closure=closure, period=period, **aggregates)
    pending.replace(target)
    (output / f"{split}_coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-root", action="append", type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=("train", "dev"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    splits = [split for split in ("train", "dev", "test") if split in args.splits]
    check_audit_split_separation(args.data_dir, splits=splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    caches = _cache_index(args.cache_root or DEFAULT_CACHE_ROOTS)
    for split in splits:
        prepare_split(args.data_dir, split, args.output_dir, caches, workers=args.workers)


if __name__ == "__main__":
    main()
