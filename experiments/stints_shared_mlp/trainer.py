"""Train count/rate objectives while monitoring a common point-space metric."""
from __future__ import annotations

import keras
import tensorflow as tf


class ScoringTrainer(keras.Model):
    """Keep the inference network independent of labels and count dispersion."""

    def __init__(self, network, objective, **kwargs):
        super().__init__(**kwargs)
        self.network = network
        self.objective = objective
        self.trackers = {name: keras.metrics.Mean(name=name) for name in (
            "loss", "home_loss", "away_loss", "diff_loss", "regularization",
            "home_mse", "away_mse", "diff_mse", "joint_mse",
            "home_mae", "away_mae", "diff_mae",
        )}

    @property
    def metrics(self):
        return list(self.trackers.values())

    def call(self, features, training=False):
        return self.network(features, training=training)

    def _loss(self, target, prediction, minutes):
        terms = self.objective.components(target, prediction, minutes)
        regularization = (tf.add_n(self.network.losses) if self.network.losses
                          else tf.constant(0., tf.float32))
        loss = tf.reduce_mean(terms["total"]) + regularization
        tf.debugging.assert_all_finite(loss, "Nonfinite scoring objective")
        return loss, terms, regularization

    def _update(self, target, prediction, terms, regularization):
        # Update per-example vectors, so the short last batch has correct weight.
        errors = prediction - target
        diff_error = errors[:, 0] - errors[:, 1]
        squared = tf.square(errors)
        diff_squared = tf.square(diff_error)
        values = dict(
            loss=terms["total"] + regularization,
            home_loss=terms["home"], away_loss=terms["away"], diff_loss=terms["diff"],
            regularization=tf.fill(tf.shape(diff_error), regularization),
            home_mse=squared[:, 0], away_mse=squared[:, 1], diff_mse=diff_squared,
            joint_mse=(squared[:, 0] + squared[:, 1] + diff_squared) / 3.,
            home_mae=tf.abs(errors[:, 0]), away_mae=tf.abs(errors[:, 1]),
            diff_mae=tf.abs(diff_error),
        )
        for name, value in values.items():
            self.trackers[name].update_state(value)
        return {name: metric.result() for name, metric in self.trackers.items()}

    def train_step(self, data):
        features, target, weights = keras.utils.unpack_x_y_sample_weight(data)
        if weights is not None:
            raise ValueError("This experiment uses its recorded objective without sample weights")
        with tf.GradientTape() as tape:
            prediction = self(features, training=True)
            loss, terms, regularization = self._loss(target, prediction, features["minutes"])
        variables = self.trainable_variables
        gradients = tape.gradient(loss, variables)
        pairs = [(gradient, variable) for gradient, variable in zip(gradients, variables)
                 if gradient is not None]
        for gradient, _ in pairs:
            tf.debugging.assert_all_finite(tf.convert_to_tensor(gradient), "Nonfinite gradient")
        self.optimizer.apply_gradients(pairs)
        return self._update(target, prediction, terms, regularization)

    def test_step(self, data):
        features, target, weights = keras.utils.unpack_x_y_sample_weight(data)
        if weights is not None:
            raise ValueError("Explicit sample weights are unsupported")
        prediction = self(features, training=False)
        _, terms, regularization = self._loss(target, prediction, features["minutes"])
        return self._update(target, prediction, terms, regularization)
