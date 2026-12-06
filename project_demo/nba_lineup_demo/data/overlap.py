"""Reconstruct observed overlap in the same order as the two active rosters."""

import numpy as np


LINEUP_COLUMNS = {
    side: [f"{side}_player_{slot}_id" for slot in range(1, 6)]
    for side in ("home", "away")
}


def build_overlap(stints, home, away, game_minutes):
    """Return the three unpadded overlap matrices in seconds.

    Source intervals use elapsed integer tenths. Accumulating in those units
    preserves even a single tick of valid observed overlap.
    """
    clock = stints[["start_tenths", "end_tenths"]].to_numpy(dtype=float)
    durations = stints.duration_seconds.to_numpy(dtype=float)
    if not np.isfinite(clock).all() or not np.equal(clock, np.floor(clock)).all():
        raise ValueError("noninteger or missing stint clock")

    # Verify that the stints cover the entire game in order.
    order = np.argsort(clock[:, 0], kind="stable")
    starts, ends = clock[order].astype(np.int64).T
    ticks = ends - starts
    if (starts[0] != 0 or ends[-1] != game_minutes * 600
            or np.any(ticks <= 0) or not np.array_equal(starts[1:], ends[:-1])):
        raise ValueError("stint clock does not cover the game contiguously")
    if not np.allclose(durations[order], ticks / 10, atol=1e-7, rtol=0):
        raise ValueError("stint durations disagree with the clock")

    home_indices = _lineup_indices(stints.iloc[order], "home", home.player_id)
    away_indices = _lineup_indices(stints.iloc[order], "away", away.player_id)

    # Accumulate teammate and opponent overlap for each lineup interval.
    home_coplay = np.zeros((len(home), len(home)), dtype=np.int64)
    away_coplay = np.zeros((len(away), len(away)), dtype=np.int64)
    cross_coplay = np.zeros((len(home), len(away)), dtype=np.int64)

    for home_slots, away_slots, duration in zip(home_indices, away_indices, ticks):
        home_coplay[np.ix_(home_slots, home_slots)] += duration
        away_coplay[np.ix_(away_slots, away_slots)] += duration
        cross_coplay[np.ix_(home_slots, away_slots)] += duration

    # The diagonal records individual court time, which must match the box score.
    for side, matrix, roster in (("home", home_coplay, home), ("away", away_coplay, away)):
        observed = np.diag(matrix) / 10
        if not np.allclose(observed, roster.minutes.to_numpy() * 60, atol=0.6 + 1e-8, rtol=0):
            raise ValueError(f"{side} reconstructed player exposure differs from official minutes")

    return {
        "home_coplay": home_coplay / 10,
        "away_coplay": away_coplay / 10,
        "cross_coplay": cross_coplay / 10,
    }


def _lineup_indices(stints, side, player_ids):
    values = stints[LINEUP_COLUMNS[side]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"invalid {side} player ID in a stint")

    roster_slots = {player: slot for slot, player in enumerate(player_ids)}
    result = []
    for lineup in values.astype(np.int64):
        if len(set(lineup)) != 5 or not all(player in roster_slots for player in lineup):
            raise ValueError(f"{side} stint does not contain five distinct active roster players")
        result.append([roster_slots[player] for player in lineup])

    return result
