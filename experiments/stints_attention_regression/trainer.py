"""A small Keras training wrapper; inference needs only the two lineups."""
from __future__ import annotations

import keras
import tensorflow as tf

from .losses import stint_weights, validate_loss_config, weighted_stint_loss


class StintTrainer(keras.Model):
    """Consume point labels plus loss metadata while keeping the network simple."""

    def __init__(self, network, loss_config=None, **kwargs):
        super().__init__(**kwargs)
        self.network = network
        self.loss_config = validate_loss_config(loss_config)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.mse_tracker = keras.metrics.MeanSquaredError(name="mse")
        self.mae_tracker = keras.metrics.MeanAbsoluteError(name="mae")
        self.rmse_tracker = keras.metrics.RootMeanSquaredError(name="rmse")

    def call(self, inputs, training=False):
        return self.network(inputs, training=training)

    @property
    def metrics(self):
        return [self.loss_tracker, self.mse_tracker, self.mae_tracker, self.rmse_tracker]

    def _update_metrics(self, targets, predictions):
        weights = stint_weights(targets, **self.loss_config)
        errors = tf.reshape(predictions - targets["margin"], [-1])
        # Track a ratio over all examples, rather than averaging batch ratios.
        self.loss_tracker.update_state(tf.square(errors), sample_weight=weights)
        for metric in (self.mse_tracker, self.mae_tracker, self.rmse_tracker):
            metric.update_state(targets["margin"], predictions)
        return {metric.name: metric.result() for metric in self.metrics}

    def train_step(self, data):
        features, targets, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise ValueError("Sample weights are calculated from stint metadata inside the loss")
        with tf.GradientTape() as tape:
            predictions = self(features, training=True)
            loss = weighted_stint_loss(targets["margin"], predictions, targets,
                                       **self.loss_config)
        tf.debugging.assert_all_finite(loss, "Nonfinite weighted regression loss")
        variables = self.network.trainable_variables
        gradients = tape.gradient(loss, variables)
        self.optimizer.apply_gradients(zip(gradients, variables))
        return self._update_metrics(targets, predictions)

    def test_step(self, data):
        features, targets, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise ValueError("Sample weights are calculated from stint metadata inside the loss")
        predictions = self(features, training=False)
        return self._update_metrics(targets, predictions)
