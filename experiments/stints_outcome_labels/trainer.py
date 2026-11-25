"""Train either target while selecting with a common, unweighted outcome BCE."""
from __future__ import annotations

import keras
import tensorflow as tf

from .targets import LABEL_KINDS, per_example_bce


class OutcomeTrainer(keras.Model):
    """Keep the inference network independent of training-label construction."""

    def __init__(self, network, label_kind="outcome", **kwargs):
        super().__init__(**kwargs)
        if label_kind not in LABEL_KINDS:
            raise ValueError(f"label_kind must be one of {LABEL_KINDS}")
        self.network = network
        self.label_kind = label_kind
        self.trackers = {name: keras.metrics.Mean(name=name) for name in (
            "loss", "training_bce", "outcome_bce", "regularization",
            "score_mse", "non_tie_accuracy")}

    @property
    def metrics(self):
        return list(self.trackers.values())

    def call(self, features, training=False):
        return self.network(features, training=training)

    def _terms(self, targets, predictions):
        if not isinstance(targets, dict) or set(targets) != {"training", "outcome"}:
            raise ValueError("Targets must contain training and outcome labels")
        training_bce = per_example_bce(targets["training"], predictions)
        outcome_bce = per_example_bce(targets["outcome"], predictions)
        outcome = tf.reshape(tf.cast(targets["outcome"], tf.float32), [-1])
        tf.debugging.assert_equal(tf.reduce_all((outcome == 0.) | (outcome == .5) | (outcome == 1.)),
                                  True, "Common outcome targets must be 0, 0.5 or 1")
        regularization = (tf.add_n(self.network.losses) if self.network.losses
                          else tf.constant(0., tf.float32))
        loss = tf.reduce_mean(training_bce) + regularization
        tf.debugging.assert_all_finite(loss, "Nonfinite outcome-label objective")
        return loss, training_bce, outcome_bce, outcome, regularization

    def _update(self, prediction, training_bce, outcome_bce, outcome, regularization):
        prediction = tf.reshape(prediction, [-1])
        non_tied = outcome != .5
        # An exactly neutral prediction is wrong for an actual non-tie.
        correct = tf.cast(tf.sign(prediction - .5) == tf.sign(outcome - .5), tf.float32)
        values = dict(loss=training_bce + regularization, training_bce=training_bce,
                      outcome_bce=outcome_bce,
                      regularization=tf.fill(tf.shape(outcome), regularization),
                      score_mse=tf.square(prediction - outcome))
        for name, value in values.items():
            self.trackers[name].update_state(value)
        self.trackers["non_tie_accuracy"].update_state(correct, sample_weight=tf.cast(non_tied, tf.float32))
        return {name: metric.result() for name, metric in self.trackers.items()}

    def train_step(self, data):
        features, targets, sample_weights = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weights is not None:
            raise ValueError("Matched outcome-label runs use equal weight per stint")
        with tf.GradientTape() as tape:
            prediction = self(features, training=True)
            loss, training_bce, outcome_bce, outcome, regularization = self._terms(targets, prediction)
        variables = self.network.trainable_variables
        gradients = tape.gradient(loss, variables)
        pairs = [(gradient, variable) for gradient, variable in zip(gradients, variables)
                 if gradient is not None]
        for gradient, _ in pairs:
            tf.debugging.assert_all_finite(tf.convert_to_tensor(gradient), "Nonfinite gradient")
        self.optimizer.apply_gradients(pairs)
        return self._update(prediction, training_bce, outcome_bce, outcome, regularization)

    def test_step(self, data):
        features, targets, sample_weights = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weights is not None:
            raise ValueError("Explicit sample weights are unsupported")
        prediction = self(features, training=False)
        _, training_bce, outcome_bce, outcome, regularization = self._terms(targets, prediction)
        return self._update(prediction, training_bce, outcome_bce, outcome, regularization)
