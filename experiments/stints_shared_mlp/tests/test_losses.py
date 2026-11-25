"""Closed-form likelihood, short-exposure, gradient and serialization checks."""
from __future__ import annotations

import math
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_shared_mlp.losses import StintObjective


class ObjectiveTests(unittest.TestCase):
    def test_poisson_includes_zero_targets_and_normalizing_constants(self):
        objective = StintObjective("poisson")
        actual = np.array([[0., 2.], [3., 1.]], np.float32)
        mean = np.array([[1., 3.], [2., 0.5]], np.float32)
        values = objective.components(actual, mean, [[0.1], [2.]])
        expected = np.array([[1., 3. - 2. * math.log(3.) + math.log(2.)],
                             [2. - 3. * math.log(2.) + math.log(6.),
                              0.5 - math.log(0.5)]])
        np.testing.assert_allclose(values["home"], expected[:, 0], rtol=1e-6)
        np.testing.assert_allclose(values["away"], expected[:, 1], rtol=1e-6)
        np.testing.assert_allclose(values["total"],
                                   values["home"] + values["away"] + values["diff"])
        self.assertEqual(objective.trainable_variables, [])

    def test_nb_matches_independent_integer_shape_probability(self):
        # For integer r, NB probability is comb(y+r-1,y) p**r (1-p)**y.
        objective = StintObjective("negative_binomial", nb_initial_concentration=2.)
        actual = np.array([[0., 3.], [2., 5.], [1., 0.]], np.float32)
        mean = np.array([[0.2, 1.5], [2., 3.], [0.8, 0.1]], np.float32)
        minutes = np.array([[0.5], [1.], [2.]], np.float32)
        values = objective.components(actual, mean, minutes)
        expected = np.empty_like(mean)
        for i, t in enumerate(minutes[:, 0]):
            r = int(2 * t)
            for side in range(2):
                y, mu = int(actual[i, side]), float(mean[i, side])
                p = r / (r + mu)
                probability = math.comb(y + r - 1, y) * p ** r * (1 - p) ** y
                expected[i, side] = -math.log(probability)
        np.testing.assert_allclose(values["home"], expected[:, 0], rtol=1e-6)
        np.testing.assert_allclose(values["away"], expected[:, 1], rtol=1e-6)
        self.assertEqual(len(objective.trainable_variables), 1)
        self.assertAlmostEqual(float(objective.concentration_per_minute), 2., places=6)

    def test_huber_floor_and_signed_difference(self):
        objective = StintObjective("duration_huber", duration_floor_minutes=0.25)
        actual = np.array([[0., 3.], [0., 3.]], np.float32)
        mean = np.zeros((2, 2), np.float32)
        values = objective.components(actual, mean, [[0.0001], [0.25]])
        # Error magnitude 3 / sqrt(.25) = 6; Huber_1.5(6) = 7.875.
        np.testing.assert_allclose(values["home"], [0., 0.])
        np.testing.assert_allclose(values["away"], [7.875, 7.875])
        np.testing.assert_allclose(values["diff"], [7.875, 7.875])
        np.testing.assert_allclose(values["total"], [15.75, 15.75])

    def test_count_likelihood_uses_real_exposure_not_huber_floor(self):
        duration = np.array([[0.001], [0.1]], np.float32)
        mean = duration * np.array([[2., 3.]], np.float32)
        actual = np.zeros((2, 2), np.float32)
        poisson = StintObjective("poisson").components(actual, mean, duration)
        np.testing.assert_allclose(poisson["home"], mean[:, 0], rtol=1e-6)
        nb = StintObjective("negative_binomial", nb_initial_concentration=2.)
        values = nb.components(actual, mean, duration)
        expected = 2. * duration[:, 0] * math.log(2.)
        np.testing.assert_allclose(values["home"], expected, rtol=1e-6)

    def test_shared_margin_component_and_configurable_weights(self):
        actual, mean, minutes = [[0., 3.]], [[2., 1.]], [[0.01]]
        differences = []
        for name in ("duration_huber", "poisson", "negative_binomial"):
            objective = StintObjective(name, home_weight=0., away_weight=0., diff_weight=2.)
            values = objective.components(actual, mean, minutes)
            np.testing.assert_allclose(values["total"], 2. * values["diff"])
            differences.append(float(values["diff"][0]))
        np.testing.assert_allclose(differences, [10.875] * 3)

    def test_gradients_and_losses_are_finite_for_tiny_and_large_exposure(self):
        minutes = tf.constant([[1e-8], [0.01], [1.], [100.]], tf.float32)
        actual = tf.constant([[0., 3.], [2., 0.], [100., 1.], [0., 500.]], tf.float32)
        for name in ("duration_huber", "poisson", "negative_binomial"):
            with self.subTest(loss=name):
                objective = StintObjective(name)
                raw_rates = tf.Variable([[0., 1.], [1., 0.], [-5., 5.], [10., -10.]])
                with tf.GradientTape() as tape:
                    predictions = tf.nn.softplus(raw_rates) * minutes
                    loss = tf.reduce_mean(objective(actual, predictions, minutes))
                variables = [raw_rates] + objective.trainable_variables
                gradients = tape.gradient(loss, variables)
                self.assertTrue(np.isfinite(float(loss)))
                for gradient in gradients:
                    self.assertIsNotNone(gradient)
                    self.assertTrue(np.isfinite(gradient.numpy()).all())
                if name == "negative_binomial":
                    self.assertGreater(abs(float(gradients[-1])), 1e-6)

    def test_zero_means_are_guarded_and_nb_approaches_poisson(self):
        actual = tf.constant([[0., 3.], [2., 1.]])
        means = tf.constant([[0., 0.], [2., 0.5]])
        for name in ("poisson", "negative_binomial"):
            result = StintObjective(name)(actual, means, tf.constant([[0.01], [1.]]))
            self.assertTrue(np.isfinite(result.numpy()).all())
        means = tf.constant([[0.1, 3.], [2., 0.5]])
        poisson = StintObjective("poisson").components(actual, means, [[1.], [1.]])
        nb = StintObjective("negative_binomial", nb_initial_concentration=1e6)
        values = nb.components(actual, means, [[1.], [1.]])
        np.testing.assert_allclose(values["home"], poisson["home"], rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(values["away"], poisson["away"], rtol=2e-5, atol=1e-6)

    def test_serialization_retains_config_and_trained_dispersion(self):
        objective = StintObjective("negative_binomial", huber_delta=1.2,
                                   duration_floor_minutes=.5, diff_weight=.4)
        objective.raw_concentration.assign(-.7)
        restored = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(objective))
        restored.set_weights(objective.get_weights())
        self.assertEqual(restored.get_config(), objective.get_config())
        inputs = (tf.constant([[0., 2.]]), tf.constant([[1., 1.]]), tf.constant([[.1]]))
        np.testing.assert_allclose(restored(*inputs), objective(*inputs))

    def test_invalid_configuration_and_targets_fail(self):
        for config in ({"loss_name": "mse"}, {"huber_delta": 0},
                       {"duration_floor_minutes": 0}, {"home_weight": -1},
                       {"nb_initial_concentration": float("nan")},
                       {"home_weight": 0, "away_weight": 0, "diff_weight": 0}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                StintObjective(**config)
        objective = StintObjective("poisson")
        for actual, predicted, minutes in (([[-1., 0.]], [[1., 1.]], [[1.]]),
                                           ([[0.5, 0.]], [[1., 1.]], [[1.]]),
                                           ([[0., 0.]], [[-1., 1.]], [[1.]]),
                                           ([[0., 0.]], [[1., 1.]], [[0.]])):
            with self.subTest(actual=actual, predicted=predicted, minutes=minutes):
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    objective.components(actual, predicted, minutes)


if __name__ == "__main__":
    unittest.main()
