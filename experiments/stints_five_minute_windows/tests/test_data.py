"""Compact loading rejects row leakage and malformed starting lineups."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_five_minute_windows.data import load_split, check_split_separation


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        np.save(self.root / "profiles.npy", np.arange(30, dtype=np.float32).reshape(10, 3))
        (self.root / "feature_manifest.json").write_text(json.dumps({"feature_names": ["a", "b", "c"]}))
        self.arrays = dict(home_indices=np.array([[0, 1, 2, 3, 4]] * 2, np.int32),
                           away_indices=np.array([[5, 6, 7, 8, 9]] * 2, np.int32),
                           context=np.array([[0, 0], [0, 600 / 28800]], np.float32),
                           margin=np.array([0, -3], np.float32), game_ids=np.array(["001", "001"]),
                           start_tenths=np.array([0, 600], np.int32), end_tenths=np.array([3000, 3600], np.int32))
        np.savez(self.root / "train.npz", **self.arrays)

    def test_gather_and_ties(self):
        split = load_split(self.root, "train")
        self.assertEqual(split.features([0])["home"].shape, (1, 5, 3))
        np.testing.assert_array_equal(split.features([0])["away"][0, 0], [15, 16, 17])
        self.assertEqual(split.margin[0], 0)

    def test_game_overlap_rejected(self):
        np.savez(self.root / "dev.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "Games overlap"):
            check_split_separation(load_split(self.root, "train"), load_split(self.root, "dev"))

    def test_future_or_invalid_window_rejected(self):
        self.arrays["end_tenths"][0] += 1
        np.savez(self.root / "train.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "five-minute"):
            load_split(self.root, "train")

    def test_duplicate_player_rejected(self):
        self.arrays["away_indices"][0, 0] = 0
        np.savez(self.root / "train.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "twice"):
            load_split(self.root, "train")


if __name__ == "__main__":
    unittest.main()
