"""Numerical target construction and stable BCE with ties retained."""
import math
import unittest

import numpy as np
import tensorflow as tf

from experiments.stints_outcome_labels.targets import make_targets, per_example_bce


class TargetTests(unittest.TestCase):
    def test_soft_labels_match_the_five_agreed_examples(self):
        points = np.array([[6, 2], [12, 8], [5, 5], [2, 6], [14, 2]])
        minutes = np.array([[2], [2], [2], [2], [4]])
        labels = make_targets(points, minutes, "soft")
        expected = [1. / (1. + math.exp(-(h - a) / math.sqrt(1 + h + a + t)))
                    for (h, a), t in zip(points, minutes[:, 0])]
        np.testing.assert_allclose(labels[:, 0], expected, rtol=1e-7)
        self.assertEqual(labels.dtype, np.float32)
        self.assertEqual(labels.shape, (5, 1))
        self.assertLess(labels[1, 0], labels[0, 0])

    def test_outcome_labels_and_complement_symmetry(self):
        points = np.array([[6, 2], [12, 8], [5, 5], [2, 6], [0, 0]])
        minutes = np.array([2., 2., 2., 2., 1.])
        np.testing.assert_array_equal(make_targets(points, minutes, "outcome")[:, 0], [1, 1, .5, 0, .5])
        for kind in ("soft", "outcome"):
            np.testing.assert_allclose(make_targets(points[:, ::-1], minutes, kind),
                                       1 - make_targets(points, minutes, kind), atol=1e-7)

    def test_longer_duration_softens_fixed_margin_and_zero_zero_is_neutral(self):
        points = np.array([[6, 2], [6, 2], [0, 0]])
        labels = make_targets(points, [1, 6, 2], "soft")[:, 0]
        self.assertLess(labels[1], labels[0])
        self.assertEqual(labels[2], .5)

    def test_invalid_counts_durations_and_kind_are_rejected(self):
        for points in ([[1, -1]], [[1.5, 0]], [[np.nan, 1]], [1, 2], [[1, 2, 3]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                make_targets(points, [1], "soft")
        for minutes in ([0], [-1], [np.nan], [1, 2], [[1, 2]]):
            with self.subTest(minutes=minutes), self.assertRaises(ValueError):
                make_targets([[1, 0]], minutes, "outcome")
        with self.assertRaises(ValueError):
            make_targets([[1, 0]], [1], "unknown")

    def test_bce_matches_independent_closed_form_with_fractional_targets(self):
        target = np.array([[1.], [.5], [0.], [.77]], np.float32)
        prediction = np.array([[.8], [.3], [.1], [.61]], np.float32)
        expected = -(target[:, 0] * np.log(prediction[:, 0])
                     + (1 - target[:, 0]) * np.log1p(-prediction[:, 0]))
        actual = per_example_bce(target, prediction).numpy()
        self.assertEqual(actual.shape, (4,))
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_bce_extremes_and_gradients_remain_finite(self):
        prediction = tf.Variable([[0.], [1.], [.2], [.7]], dtype=tf.float32)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(per_example_bce([[1.], [0.], [.5], [.77]], prediction))
        gradient = tape.gradient(loss, prediction)
        self.assertTrue(np.isfinite(loss.numpy()))
        self.assertTrue(np.isfinite(gradient.numpy()).all())
        for target, predicted in (([[1, 0]], [[.2, .3]]), ([1], [.2, .3]), ([2], [.2]), ([0], [np.nan])):
            with self.subTest(target=target, prediction=predicted), self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                per_example_bce(target, predicted)


if __name__ == "__main__":
    unittest.main()
