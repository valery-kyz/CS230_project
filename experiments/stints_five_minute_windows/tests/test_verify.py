"""Independent normalizer honors training-only missing/binary/range policies."""
import unittest

import numpy as np

from experiments.stints_five_minute_windows.verify import independent_normalization


class IndependentNormalizationTests(unittest.TestCase):
    def test_missing_rows_enter_variance_denominator_and_dev_does_not_fit(self):
        raw = np.array([[1., 0., 0., np.nan], [3., 1., .5, np.nan],
                        [np.nan, np.nan, 1., np.nan], [100., 1., .25, 999.]], dtype=np.float32)
        names = ["continuous", "binary", "fraction", "missing"]
        actual, state = independent_normalization(raw, [0, 1, 2], names, ["binary"], {"fraction": 1.})
        lo, hi = 1.01, 2.99
        scale = np.sqrt(((lo-2.)**2+(hi-2.)**2)/3)
        expected = np.array([[(lo-2.)/scale, 0., 0., 0.], [(hi-2.)/scale, 1., .5, 0.],
                             [0., 0., 1., 0.], [(hi-2.)/scale, 1., .25, 999.]], dtype=np.float32)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
        self.assertEqual(state["training_unique_profiles"], 3)
        self.assertEqual(state["observed_counts"], [2, 2, 3, 0])
        self.assertEqual(state["all_missing_features"], ["missing"])
        self.assertEqual(state["impute_values"], [2., 0., .5, 0.])
        raw[3, 0] = 1e20
        _, changed = independent_normalization(raw, [0, 1, 2], names, ["binary"], {"fraction": 1.})
        self.assertEqual(state, changed)

    def test_duplicate_training_indices_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique training"):
            independent_normalization(np.zeros((3, 1), np.float32), [0, 0], ["x"])


if __name__ == "__main__":
    unittest.main()
