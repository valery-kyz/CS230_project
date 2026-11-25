"""Matched three-target objectives for exposure-aware stint scoring.

The network predicts home/away point totals, not points-per-minute labels.
Count likelihoods apply only to these nonnegative totals.  Their difference is
signed, so every objective uses the same auxiliary duration-aware Huber margin
term instead of applying a count distribution to the margin.  This is a
composite objective, not a joint likelihood for three independent outcomes.

Negative-binomial shape is exposure * concentration_per_minute.  At fixed
scoring rate this gives variance proportional to exposure, rather than the
quadratic exposure term produced by a fixed per-stint NB shape.
"""
from __future__ import annotations

import math
from numbers import Real

import keras
import tensorflow as tf


LOSS_NAMES = ("duration_huber", "poisson", "negative_binomial")


def _positive_number(name, value, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0)):
        condition = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {condition} number")
    return float(value)


@keras.saving.register_keras_serializable(package="stints_shared_mlp")
class StintObjective(keras.layers.Layer):
    """Return a loss vector for aligned (N, 2) point totals and stint minutes.

    Weights multiply the three component losses before summing.  Defaults give
    the margin explicit additional emphasis, since it is derived from the same
    two point targets.  The Huber denominator has a configurable duration floor;
    durations themselves remain unchanged in the model and count likelihoods.

    Only ``negative_binomial`` owns a trainable scalar.  Include this layer's
    trainable variables when optimizing and preserve its weights in checkpoints.
    """

    def __init__(self, loss_name="duration_huber", huber_delta=1.5,
                 duration_floor_minutes=0.25, home_weight=1.0, away_weight=1.0,
                 diff_weight=1.0, nb_initial_concentration=2.0, **kwargs):
        super().__init__(**kwargs)
        if loss_name not in LOSS_NAMES:
            raise ValueError(f"loss_name must be one of {LOSS_NAMES}")
        self.loss_name = loss_name
        self.huber_delta = _positive_number("huber_delta", huber_delta)
        self.duration_floor_minutes = _positive_number(
            "duration_floor_minutes", duration_floor_minutes)
        self.home_weight = _positive_number("home_weight", home_weight, allow_zero=True)
        self.away_weight = _positive_number("away_weight", away_weight, allow_zero=True)
        self.diff_weight = _positive_number("diff_weight", diff_weight, allow_zero=True)
        if self.home_weight + self.away_weight + self.diff_weight == 0:
            raise ValueError("At least one target weight must be positive")
        self.nb_initial_concentration = _positive_number(
            "nb_initial_concentration", nb_initial_concentration)
        self.raw_concentration = None
        if self.loss_name == "negative_binomial":
            # Stable inverse softplus, including for large initial concentrations.
            initial = (self.nb_initial_concentration
                       + math.log(-math.expm1(-self.nb_initial_concentration)))
            self.raw_concentration = self.add_weight(
                name="raw_concentration", shape=(),
                initializer=keras.initializers.Constant(initial), trainable=True)
        # All state is allocated above; components() can be used directly by a
        # custom trainer without Keras trying to infer an input-dependent build.
        self.built = True

    @property
    def concentration_per_minute(self):
        """Positive shared NB shape per minute, or None for the other losses."""
        if self.raw_concentration is None:
            return None
        value = tf.nn.softplus(self.raw_concentration)
        return tf.maximum(value, tf.cast(1e-12, value.dtype))

    def get_config(self):
        return super().get_config() | dict(
            loss_name=self.loss_name, huber_delta=self.huber_delta,
            duration_floor_minutes=self.duration_floor_minutes,
            home_weight=self.home_weight, away_weight=self.away_weight,
            diff_weight=self.diff_weight,
            nb_initial_concentration=self.nb_initial_concentration)

    def _inputs(self, points_true, points_pred, minutes):
        # Float64 intermediates avoid cancellation in NB lgamma/log terms.  The
        # returned losses use the layer compute dtype and gradients flow back
        # through these casts to the network's ordinary float32 weights.
        actual = tf.cast(points_true, tf.float64)
        predicted = tf.cast(points_pred, tf.float64)
        exposure = tf.reshape(tf.cast(minutes, tf.float64), [-1])
        tf.debugging.assert_rank(actual, 2, "Point targets must have shape (N, 2)")
        tf.debugging.assert_rank(predicted, 2, "Point predictions must have shape (N, 2)")
        tf.debugging.assert_equal(tf.shape(actual), tf.shape(predicted))
        tf.debugging.assert_equal(tf.shape(actual)[1], 2)
        tf.debugging.assert_equal(tf.shape(actual)[0], tf.size(exposure))
        tf.debugging.assert_positive(tf.shape(actual)[0], "Require a nonempty batch")
        for value, label in ((actual, "point targets"), (predicted, "point predictions"),
                             (exposure, "minutes")):
            tf.debugging.assert_all_finite(value, f"Nonfinite {label}")
        tf.debugging.assert_non_negative(actual, "Point targets must be nonnegative counts")
        tf.debugging.assert_equal(actual, tf.floor(actual), "Point targets must be integer counts")
        tf.debugging.assert_non_negative(predicted, "Point predictions must be nonnegative")
        tf.debugging.assert_positive(exposure, "Actual stint minutes must be positive")
        return actual, predicted, exposure

    def _huber(self, residual):
        absolute = tf.abs(residual)
        delta = tf.cast(self.huber_delta, residual.dtype)
        quadratic = tf.minimum(absolute, delta)
        return 0.5 * tf.square(quadratic) + delta * (absolute - quadratic)

    def components(self, points_true, points_pred, minutes):
        """Return home, away, diff and weighted total vectors, each shape (N,)."""
        actual, predicted, exposure = self._inputs(points_true, points_pred, minutes)
        scale = tf.sqrt(tf.maximum(exposure, self.duration_floor_minutes))
        errors = actual - predicted
        difference = self._huber((errors[:, 0] - errors[:, 1]) / scale)
        if self.loss_name == "duration_huber":
            team = self._huber(errors / scale[:, None])
        else:
            # A numerical positivity guard, not a replacement of short exposure
            # by the Huber floor.  Zero observations remain entirely valid.
            mean = tf.maximum(predicted, tf.constant(1e-12, tf.float64))
            if self.loss_name == "poisson":
                team = mean - tf.math.xlogy(actual, mean) + tf.math.lgamma(actual + 1.0)
            else:
                shape = exposure[:, None] * tf.cast(self.concentration_per_minute, tf.float64)
                team = (tf.math.lgamma(actual + 1.0) + tf.math.lgamma(shape)
                        - tf.math.lgamma(actual + shape)
                        + shape * tf.math.log1p(mean / shape)
                        + actual * tf.math.log1p(shape / mean))
        home, away = team[:, 0], team[:, 1]
        total = (self.home_weight * home + self.away_weight * away
                 + self.diff_weight * difference)
        return {name: tf.cast(value, self.compute_dtype) for name, value in
                dict(home=home, away=away, diff=difference, total=total).items()}

    def call(self, points_true, points_pred, minutes):
        return self.components(points_true, points_pred, minutes)["total"]
