"""Keep direction accuracy explicit about ties and zero predicted margins."""
import unittest

import numpy as np

from experiments.stints_shared_mlp.metrics import point_metrics


class MetricTests(unittest.TestCase):
    def test_direction_accuracy_excludes_actual_ties_and_counts_predicted_ties_as_wrong(self):
        target = np.array([[3, 1], [1, 3], [2, 2], [2, 1]], dtype=float)
        prediction = np.array([[2, 1], [1, 2], [8, 1], [2, 2]], dtype=float)
        result = point_metrics(target, prediction)
        self.assertEqual(result["non_tied_examples"], 3)
        self.assertEqual(result["tied_examples"], 1)
        self.assertAlmostEqual(result["non_tied_direction_accuracy"], 2 / 3)

    def test_all_tied_cohort_has_no_direction_accuracy(self):
        result = point_metrics(np.array([[0, 0], [2, 2]]), np.array([[1, 0], [2, 3]]))
        self.assertEqual(result["non_tied_examples"], 0)
        self.assertEqual(result["tied_examples"], 2)
        self.assertIsNone(result["non_tied_direction_accuracy"])


if __name__ == "__main__":
    unittest.main()
