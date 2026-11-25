"""Construct the two agreed targets and compute per-example cross-entropy.

The continuous target is an experimental advantage score. The discrete
1/0.5/0 target estimates expected outcome credit with ties receiving half
credit. Neither target is an outright-win indicator when actual ties exist.
"""
from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf


LABEL_KINDS = ("soft", "outcome")


def make_targets(points, minutes, label_kind):
    """Return float32 (N, 1) labels from aligned H/A counts and actual minutes."""
    if label_kind not in LABEL_KINDS:
        raise ValueError(f"label_kind must be one of {LABEL_KINDS}")
    points = np.asarray(points, dtype=np.float64)
    duration = np.asarray(minutes, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points != np.floor(points))):
        raise ValueError("Require finite nonnegative integer point targets with shape (N, 2)")
    if (duration.shape not in {(len(points),), (len(points), 1)}
            or not np.isfinite(duration).all() or np.any(duration <= 0)):
        raise ValueError("Require aligned positive finite stint minutes")
    difference = points[:, 0] - points[:, 1]
    if label_kind == "outcome":
        target = np.where(difference > 0, 1., np.where(difference < 0, 0., .5))
    else:
        # Fixed coefficients a=b=c=1; duration is minutes, never seconds.
        standardized = difference / np.sqrt(1. + points.sum(axis=1) + duration.reshape(-1))
        target = np.empty_like(standardized)
        positive = standardized >= 0
        target[positive] = 1. / (1. + np.exp(-standardized[positive]))
        exponential = np.exp(standardized[~positive])
        target[~positive] = exponential / (1. + exponential)
    return target.astype(np.float32).reshape(-1, 1)


def _probability_vector(values, name):
    values = tf.cast(tf.convert_to_tensor(values), tf.float32)
    tf.debugging.assert_rank_in(values, [1, 2], f"{name} must have shape (N,) or (N, 1)")
    tf.debugging.assert_positive(tf.shape(values)[0], "Require a nonempty batch")
    tf.debugging.assert_equal(tf.size(values), tf.shape(values)[0], f"{name} must have one value per row")
    tf.debugging.assert_all_finite(values, f"Nonfinite {name}")
    tf.debugging.assert_greater_equal(values, 0., f"{name} must be in [0, 1]")
    tf.debugging.assert_less_equal(values, 1., f"{name} must be in [0, 1]")
    return tf.reshape(values, [-1])


def per_example_bce(y_true, y_pred):
    """Stable float32 BCE vector, retaining fractional targets and observed ties."""
    target = _probability_vector(y_true, "labels")
    prediction = _probability_vector(y_pred, "predictions")
    tf.debugging.assert_equal(tf.shape(target), tf.shape(prediction), "Labels and predictions must align")
    epsilon = tf.cast(keras.backend.epsilon(), tf.float32)
    prediction = tf.clip_by_value(prediction, epsilon, 1. - epsilon)
    return -(target * tf.math.log(prediction) + (1. - target) * tf.math.log1p(-prediction))
