"""Point regression loss and deterministic, metadata-based sample weights.

These functions never inspect predictions when deciding which examples to
downweight. All hyperparameters stay fixed during a training run.
"""
from __future__ import annotations

import math

import tensorflow as tf


DEFAULT_LOSS_CONFIG = dict(
    short_stint_weight=1.0,
    garbage_time_weight=1.0,
    short_stint_seconds=120.0,
    early_seconds_remaining=540.0,
    late_seconds_remaining=360.0,
    early_margin=25.0,
    middle_margin=20.0,
    late_margin=10.0,
    max_starters_on_court=2,
)


def validate_loss_config(config=None):
    """Return a complete, validated configuration; reject misspelled options."""
    overrides = dict(config or {})
    if set(overrides) - set(DEFAULT_LOSS_CONFIG):
        raise ValueError(f"Unknown loss options: {sorted(set(overrides) - set(DEFAULT_LOSS_CONFIG))}")
    values = DEFAULT_LOSS_CONFIG | overrides
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in values.values()):
        raise ValueError("Loss options must be finite numbers")
    for key in ("short_stint_weight", "garbage_time_weight"):
        if not 0 < values[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if values["short_stint_seconds"] <= 0:
        raise ValueError("short_stint_seconds must be positive")
    if not 0 <= values["late_seconds_remaining"] < values["early_seconds_remaining"] <= 720:
        raise ValueError("Require 0 <= late < early seconds remaining <= 720")
    if not values["early_margin"] >= values["middle_margin"] >= values["late_margin"] > 0:
        raise ValueError("Require early_margin >= middle_margin >= late_margin > 0")
    maximum = values["max_starters_on_court"]
    if maximum != int(maximum) or not 0 <= maximum <= 10:
        raise ValueError("max_starters_on_court must be an integer between 0 and 10")
    return values


def _vector(metadata, key):
    value = tf.reshape(tf.cast(metadata[key], tf.float32), [-1])
    tf.debugging.assert_all_finite(value, f"Nonfinite {key}")
    return value


def garbage_time_flag(metadata, *, early_seconds_remaining=540.0,
                      late_seconds_remaining=360.0, early_margin=25.0,
                      middle_margin=20.0, late_margin=10.0,
                      max_starters_on_court=2):
    """Flag large Q4 starting leads with few combined starters on court.

    Overtime is not flagged. Clock boundaries match the existing source rule:
    exactly nine minutes uses the middle threshold; exactly six uses the late.
    """
    period = _vector(metadata, "start_period")
    remaining = _vector(metadata, "start_seconds_remaining")
    margin = _vector(metadata, "start_score_margin")
    starters = _vector(metadata, "starters_on_court")
    for value in (remaining, margin, starters):
        tf.debugging.assert_equal(tf.shape(value), tf.shape(period))
    threshold = tf.where(
        remaining > early_seconds_remaining, early_margin,
        tf.where(remaining > late_seconds_remaining, middle_margin, late_margin),
    )
    return ((period == 4) & (tf.abs(margin) >= threshold)
            & (starters <= max_starters_on_court))


def stint_weights(metadata, **config):
    """Positive weights: shorter intervals and fewer garbage-time starters weigh less."""
    values = validate_loss_config(config)
    duration = _vector(metadata, "duration_seconds")
    starters = _vector(metadata, "starters_on_court")
    tf.debugging.assert_equal(tf.shape(duration), tf.shape(starters))
    tf.debugging.assert_positive(duration, "Stint durations must be positive")
    tf.debugging.assert_greater_equal(starters, 0.0)
    tf.debugging.assert_less_equal(starters, 10.0)
    tf.debugging.assert_equal(starters, tf.floor(starters))
    rules = {key: values[key] for key in (
        "early_seconds_remaining", "late_seconds_remaining", "early_margin",
        "middle_margin", "late_margin", "max_starters_on_court")}
    garbage = tf.cast(garbage_time_flag(metadata, **rules), tf.float32)
    short_severity = tf.maximum(0.0, 1.0 - duration / values["short_stint_seconds"])
    garbage_severity = garbage * (1.0 - starters / 10.0)
    return (tf.pow(values["short_stint_weight"], short_severity)
            * tf.pow(values["garbage_time_weight"], garbage_severity))


def weighted_stint_loss(y_true, y_pred, metadata, **config):
    """Return sum(weight * squared point error) / sum(weight), including ties."""
    target = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    prediction = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    weights = stint_weights(metadata, **config)
    tf.debugging.assert_equal(tf.shape(target), tf.shape(prediction))
    tf.debugging.assert_equal(tf.shape(target), tf.shape(weights))
    tf.debugging.assert_all_finite(target, "Nonfinite point targets")
    tf.debugging.assert_all_finite(prediction, "Nonfinite point predictions")
    tf.debugging.assert_positive(tf.size(target), "Require a nonempty batch")
    return tf.reduce_sum(weights * tf.square(prediction - target)) / tf.reduce_sum(weights)
