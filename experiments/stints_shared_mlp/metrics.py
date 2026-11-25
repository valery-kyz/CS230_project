"""Common, unweighted metrics and duration strata for all loss families."""
from __future__ import annotations

import numpy as np


DURATION_BINS = (("0-15s", 0., 15.), ("15-30s", 15., 30.), ("30-60s", 30., 60.),
                 ("60-120s", 60., 120.), ("120-300s", 120., 300.), ("300s+", 300., float("inf")))


def point_metrics(target, prediction):
    target, prediction = np.asarray(target, np.float64), np.asarray(prediction, np.float64)
    if (target.ndim != 2 or target.shape[1] != 2 or prediction.shape != target.shape
            or not len(target) or not np.isfinite(target).all() or not np.isfinite(prediction).all()):
        raise ValueError("Require aligned, finite, nonempty (N, 2) scoring arrays")
    actual = np.column_stack([target, target[:, 0] - target[:, 1]])
    predicted = np.column_stack([prediction, prediction[:, 0] - prediction[:, 1]])
    error = predicted - actual
    result = {"examples": len(target)}
    for column, name in enumerate(("home", "away", "diff")):
        mse = np.mean(error[:, column] ** 2)
        result[name] = dict(mse=float(mse), rmse=float(np.sqrt(mse)),
                            mae=float(np.mean(np.abs(error[:, column]))),
                            bias=float(error[:, column].mean()),
                            actual_mean=float(actual[:, column].mean()),
                            predicted_mean=float(predicted[:, column].mean()))
    result["joint_mse"] = float(np.mean(error ** 2))
    non_tied = actual[:, 2] != 0
    result["non_tied_examples"] = int(non_tied.sum())
    result["tied_examples"] = int((~non_tied).sum())
    result["non_tied_direction_accuracy"] = (
        float(np.mean(np.sign(predicted[non_tied, 2]) == np.sign(actual[non_tied, 2])))
        if non_tied.any() else None)
    return result


def duration_metrics(target, prediction, minutes):
    seconds = np.asarray(minutes, np.float64).reshape(-1) * 60.
    if seconds.shape != (len(target),) or not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("Require aligned positive finite durations")
    result = {}
    for label, lower, upper in DURATION_BINS:
        selected = (seconds > lower) & (seconds <= upper)
        result[label] = (point_metrics(target[selected], prediction[selected]) if selected.any()
                         else {"examples": 0})
    return result
