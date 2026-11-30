"""Build a training-only attention bias from observed stint point margins."""

from pathlib import Path

import numpy as np

from experiments.whole_game_stint_aux.targets import (
    MIN_STINT_SECONDS, SIDES, _read_stints, _training_rosters,
)


POINT_BIAS_LIMIT = 5.0


def training_point_bias(data_dir, training, snapshot_dir):
    """Return teammate overlaps reweighted by signed points from training games."""
    data_dir, snapshot_dir = Path(data_dir), Path(snapshot_dir)
    game_ids, rosters = _training_rosters(data_dir, training)
    overlaps = [training[f"{side}_coplay"] for side in SIDES]
    point_margins = [np.zeros_like(overlap, dtype=np.float32) for overlap in overlaps]
    observed_pairs = [np.zeros_like(overlap, dtype=bool) for overlap in overlaps]
    lineup_left, lineup_right = np.triu_indices(5, k=1)

    total_stints = retained_stints = 0
    for row, (game_id, roster, margin) in enumerate(
        zip(game_ids, rosters, training["margin"], strict=True)
    ):
        stints, stint_count = _read_stints(snapshot_dir, game_id, roster, margin)
        total_stints += stint_count
        retained_stints += len(stints)
        if not stints:
            continue
        home, away, _, margins = zip(*stints, strict=True)
        margins = np.asarray(margins, dtype=np.float32)[:, None]
        for side, lineups in enumerate((home, away)):
            slots = np.asarray(lineups, dtype=np.int32)
            left, right = slots[:, lineup_left], slots[:, lineup_right]
            points = margins if side == 0 else -margins
            np.add.at(point_margins[side][row], (left, right), points)
            np.add.at(point_margins[side][row], (right, left), points)
            observed_pairs[side][row, left, right] = True
            observed_pairs[side][row, right, left] = True

    values = np.concatenate([points[observed] for points, observed in zip(point_margins, observed_pairs)])
    scale = float(np.std(values, dtype=np.float64)) if values.size else 0.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training pair point margins need a positive finite scale.")

    adjusted = {}
    for side, overlap, points, observed in zip(SIDES, overlaps, point_margins, observed_pairs, strict=True):
        active = training[f"{side}_weights"] > 0
        eligible = (overlap > 0) & active[:, :, None] & active[:, None, :]
        if np.any(observed & ~eligible):
            raise ValueError(f"Observed stint pairs include ineligible {side} roster slots.")
        # log(overlap * exp(bias)) adds bias before softmax. The new log row
        # total is constant within a query row and leaves that softmax intact.
        bias = np.clip(points / scale, -POINT_BIAS_LIMIT, POINT_BIAS_LIMIT)
        reweighted = overlap * np.exp(bias)
        if not np.isfinite(reweighted).all() or not np.array_equal(reweighted > 0, overlap > 0):
            raise ValueError(f"Invalid point-biased {side} overlap.")
        adjusted[f"{side}_coplay"] = reweighted

    stats = {
        "training_games": len(game_ids),
        "training_stints": total_stints,
        "retained_stints": retained_stints,
        "min_stint_seconds": MIN_STINT_SECONDS,
        "observed_teammate_pairs": int(values.size // 2),
        "point_margin_std": scale,
        "point_bias_limit": POINT_BIAS_LIMIT,
        "clipped_teammate_pairs": int(np.count_nonzero(np.abs(values) / scale > POINT_BIAS_LIMIT) // 2),
    }
    return adjusted, stats
