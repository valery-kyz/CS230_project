import unittest
import numpy as np

from experiments.stints_outcome_labels.metrics import score_metrics, calibration, duration_metrics


class MetricTests(unittest.TestCase):
    def test_half_credit_and_non_tied_accuracy_have_separate_denominators(self):
        points = np.array([[2, 0], [0, 2], [2, 2], [1, 0]])
        scores = np.array([.8, .2, .9, .5])
        result = score_metrics(points, scores)
        target = np.array([1., 0., .5, 1.])
        self.assertAlmostEqual(result["outcome_bce"],
                               np.mean(-target * np.log(scores) - (1 - target) * np.log1p(-scores)))
        self.assertAlmostEqual(result["non_tie_accuracy"], 2 / 3)
        self.assertEqual(result["tied_examples"], 1)
        self.assertAlmostEqual(result["score_mse"], np.mean((scores - target) ** 2))
        bins = calibration(points, scores)
        self.assertEqual(sum(row["count"] for row in bins), 4)
        self.assertAlmostEqual(sum(row["count"] * (row["observed_credit"] or 0) for row in bins) / 4,
                               target.mean())

    def test_all_tied_and_boundary_scores(self):
        points = np.array([[0, 0], [1, 1]])
        result = score_metrics(points, [0., 1.])
        self.assertIsNone(result["non_tie_accuracy"])
        self.assertTrue(np.isfinite(result["outcome_bce"]))
        self.assertEqual(sum(row["count"] for row in calibration(points, [0., 1.])), 2)
        self.assertEqual(sum(row["examples"] for row in duration_metrics(points, [0., 1.], [1., 3.]).values()), 2)


if __name__ == "__main__":
    unittest.main()
