"""Evaluate all training targets against the same half-credit outcome labels."""
import numpy as np

from experiments.stints_shared_mlp.metrics import DURATION_BINS


def _values(points, scores):
    points, scores = np.asarray(points, np.float64), np.asarray(scores, np.float64).reshape(-1)
    if (points.ndim != 2 or points.shape[1:] != (2,) or not len(points)
            or scores.shape != (len(points),) or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points != np.floor(points))
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Require aligned nonnegative integer (N,2) points and scores in [0,1]")
    margin = points[:, 0] - points[:, 1]
    outcome = np.where(margin > 0, 1., np.where(margin < 0, 0., .5))
    return points, scores, margin, outcome


def score_metrics(points, scores):
    _, scores, margin, outcome = _values(points, scores)
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    non_tied = margin != 0
    return dict(examples=len(scores),
        outcome_bce=float(np.mean(-outcome * np.log(clipped) - (1 - outcome) * np.log1p(-clipped))),
        score_mse=float(np.mean((scores - outcome) ** 2)),
        bias=float(np.mean(scores - outcome)), mean_score=float(scores.mean()),
        observed_mean_credit=float(outcome.mean()),
        non_tied_examples=int(non_tied.sum()), tied_examples=int((~non_tied).sum()),
        non_tie_accuracy=float(np.mean(np.sign(scores[non_tied] - .5) == np.sign(margin[non_tied])))
            if non_tied.any() else None)


def calibration(points, scores, bins=10):
    _, scores, _, outcome = _values(points, scores)
    edges = np.linspace(0., 1., bins + 1)
    assignments = np.minimum((scores * bins).astype(int), bins - 1)
    result = []
    for i in range(bins):
        selected = assignments == i
        result.append(dict(lower=float(edges[i]), upper=float(edges[i + 1]), count=int(selected.sum()),
                           mean_prediction=float(scores[selected].mean()) if selected.any() else None,
                           observed_credit=float(outcome[selected].mean()) if selected.any() else None))
    return result


def duration_metrics(points, scores, minutes):
    points, scores, _, _ = _values(points, scores)
    seconds = np.asarray(minutes, np.float64).reshape(-1) * 60.
    if seconds.shape != (len(points),) or not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("Require aligned positive finite stint durations")
    result = {}
    for label, lower, upper in DURATION_BINS:
        selected = (seconds > lower) & (seconds <= upper)
        result[label] = score_metrics(points[selected], scores[selected]) if selected.any() else {"examples": 0}
    return result
