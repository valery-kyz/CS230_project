"""Independent overlap audit rejects missing actual players and wrong exposure."""
import unittest

import numpy as np

from experiments.stints_five_minute_lineups.verify import check_game_exposures


class ExposureVerificationTests(unittest.TestCase):
    def setUp(self):
        self.starts = np.array([0, 601, 602, 3000], np.int32)
        self.ends = np.array([601, 602, 3000, 28800], np.int32)
        self.global_ids = np.array([10, 11, 12, 13], np.int32)
        self.index = np.array([[10, 11, 12, 0], [10, 11, 12, 13]], np.int32)
        self.ticks = np.array([[601, 1, 2398, 0], [1, 1, 2398, 600]], np.int32)

    def check(self, index=None, ticks=None, weights=None):
        index = self.index if index is None else index
        ticks = self.ticks if ticks is None else ticks
        weights = (ticks/3000).astype(np.float32) if weights is None else weights
        return check_game_exposures(self.starts, self.ends, self.global_ids,
                                   np.array([0, 600]), np.array([3000, 3600]), index, ticks, weights)

    def test_correct_subsecond_player_and_clipped_exposure_pass(self):
        self.assertEqual(self.check(), 7)

    def test_omitting_midminute_actual_segment_is_rejected_even_with_total_time_preserved(self):
        index, ticks = self.index.copy(), self.ticks.copy()
        index[0] = [10, 12, 0, 0]
        ticks[0] = [601, 2399, 0, 0]
        with self.assertRaisesRegex(ValueError, "missing, duplicated, or out of order"):
            self.check(index, ticks)

    def test_wrong_clipped_time_is_rejected_even_when_five_minutes_total(self):
        ticks = self.ticks.copy()
        ticks[0, 0] += 1
        ticks[0, 2] -= 1
        with self.assertRaisesRegex(ValueError, "incorrect clipped exposure"):
            self.check(ticks=ticks)

    def test_wrong_weight_and_nonzero_padding_are_rejected(self):
        weights = (self.ticks/3000).astype(np.float32)
        weights[0, 1] = 0
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.check(weights=weights)
        index = self.index.copy()
        index[0, 3] = 13
        with self.assertRaisesRegex(ValueError, "Nonzero padded"):
            self.check(index=index)


if __name__ == "__main__":
    unittest.main()
