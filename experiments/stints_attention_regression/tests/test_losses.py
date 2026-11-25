"""Check sample weighting against hand-calculated regression objectives."""
import unittest

import numpy as np
import tensorflow as tf

from experiments.stints_attention_regression.losses import (
    garbage_time_flag,
    stint_weights,
    weighted_stint_loss,
)


def metadata(duration, *, period=None, remaining=None, margin=None, starters=None):
    """Build observed stint metadata without using the regression outcome."""
    count = len(duration)
    return {
        "duration_seconds": np.asarray(duration, np.float32),
        "start_period": np.asarray(period if period is not None else [1] * count, np.float32),
        "start_seconds_remaining": np.asarray(remaining if remaining is not None else [600] * count, np.float32),
        "start_score_margin": np.asarray(margin if margin is not None else [0] * count, np.float32),
        "starters_on_court": np.asarray(starters if starters is not None else [10] * count, np.float32),
    }


class StintLossTests(unittest.TestCase):
    def test_garbage_rule_uses_starting_state_and_exact_clock_boundaries(self):
        observed = metadata(
            [60] * 8,
            period=[4, 4, 4, 4, 4, 4, 3, 5],
            remaining=[541, 540, 361, 360, 360, 360, 100, 100],
            margin=[24, -20, 19, 10, 9, 10, 40, 40],
            starters=[0, 2, 0, 2, 0, 3, 0, 0],
        )
        np.testing.assert_array_equal(
            garbage_time_flag(observed),
            [False, True, False, True, False, False, False, False],
        )

    def test_weights_discount_shorter_stints_and_fewer_starters(self):
        observed = metadata(
            [0.1, 60, 119.9, 120, 240, 240, 240],
            period=[1, 1, 1, 1, 4, 4, 4],
            remaining=[600] * 7,
            margin=[0, 0, 0, 0, 30, 30, 30],
            starters=[10, 10, 10, 10, 0, 1, 2],
        )
        weights = np.asarray(stint_weights(
            observed, short_stint_weight=0.25, garbage_time_weight=0.16,
        ))
        self.assertTrue(np.all(np.diff(weights[:4]) > 0))
        self.assertAlmostEqual(float(weights[1]), 0.5, places=6)
        self.assertAlmostEqual(float(weights[3]), 1.0, places=6)
        np.testing.assert_allclose(weights[4:], 0.16 ** np.array([1.0, 0.9, 0.8]), rtol=1e-6)
        self.assertTrue(np.all(weights > 0))

    def test_neutral_weights_reproduce_mse_and_keep_zero_margin_examples(self):
        observed = metadata([0.1, 60, 240], period=[4, 1, 1], margin=[30, 0, 0], starters=[0, 10, 10])
        actual = weighted_stint_loss(
            np.array([[0], [3], [-2]], np.float32),
            np.array([[1], [1], [0]], np.float32),
            observed,
        )
        self.assertAlmostEqual(float(actual), 3.0, places=6)
        np.testing.assert_allclose(stint_weights(observed), np.ones(3))

    def test_normalized_weighted_loss_and_gradient_match_manual_calculation(self):
        observed = metadata(
            [60, 120, 240], period=[1, 4, 1], margin=[0, 30, 0], starters=[10, 0, 10],
        )
        target = tf.constant([[0.0], [3.0], [-2.0]])
        prediction = tf.Variable([[1.0], [1.0], [0.0]])
        with tf.GradientTape() as tape:
            actual = weighted_stint_loss(
                target, prediction, observed,
                short_stint_weight=0.25, garbage_time_weight=0.25,
            )
        weights = np.array([0.5, 0.25, 1.0])
        errors = np.array([1.0, -2.0, 2.0])
        self.assertAlmostEqual(float(actual), float(np.sum(weights * errors ** 2) / weights.sum()), places=6)
        np.testing.assert_allclose(
            tape.gradient(actual, prediction).numpy().reshape(-1),
            2 * weights * errors / weights.sum(), rtol=1e-6,
        )

    def test_invalid_weight_settings_are_rejected_instead_of_zeroing_examples(self):
        observed = metadata([60])
        for key in ("short_stint_weight", "garbage_time_weight"):
            for value in (0.0, -0.1, 1.1, float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    stint_weights(observed, **{key: value})


if __name__ == "__main__":
    unittest.main()
