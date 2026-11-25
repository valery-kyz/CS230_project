"""Actual replacement players and exact durations must reach the model."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_five_minute_lineups.data import load_split, check_split_separation


class DataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        profiles = np.arange(33, dtype=np.float32).reshape(11, 3)
        np.save(self.root / "profiles.npy", profiles)
        (self.root / "feature_manifest.json").write_text(json.dumps({"feature_names": ["a", "b", "c"]}))
        np.savez(self.root / "segments.npz",
                 home_indices=np.array([[0, 1, 2, 3, 4], [10, 1, 2, 3, 4]], np.int32),
                 away_indices=np.array([[5, 6, 7, 8, 9]]*2, np.int32),
                 game_ids=np.array(["g1", "g1"]),
                 start_tenths=np.array([0, 1000], np.int32),
                 end_tenths=np.array([1000, 28800], np.int32))
        self.arrays = dict(segment_indices=np.array([[0, 1, 0], [0, 1, 0]], np.int32),
                           duration_weights=np.array([[1000/3000, 2000/3000, 0], [400/3000, 2600/3000, 0]], np.float32),
                           context=np.array([[0, 0], [0, 600/28800]], np.float32),
                           margin=np.array([0, 3], np.float32), game_ids=np.array(["g1", "g1"]),
                           start_tenths=np.array([0, 600], np.int32), end_tenths=np.array([3000, 3600], np.int32))
        np.savez(self.root / "train.npz", **self.arrays)

    def test_replacement_player_and_actual_matchups_are_gathered(self):
        split = load_split(self.root, "train")
        features = split.features([0])
        self.assertEqual(features["home"].shape, (1, 2, 5, 3))
        np.testing.assert_array_equal(features["home"][0, 0, 0], [0, 1, 2])
        np.testing.assert_array_equal(features["home"][0, 1, 0], [30, 31, 32])
        np.testing.assert_array_equal(features["context"], [[0, 0]])
        self.assertAlmostEqual(float(features["duration_weights"].sum()), 1.)

    def test_wrong_duration_weight_rejected(self):
        self.arrays["duration_weights"][0, :2] = [.5, .5]
        np.savez(self.root / "train.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "actual segment overlap"):
            load_split(self.root, "train")

    def test_another_games_segment_rejected(self):
        self.arrays["game_ids"][0] = "g2"
        np.savez(self.root / "train.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "another game's"):
            load_split(self.root, "train")

    def test_shared_games_rejected_between_splits(self):
        np.savez(self.root / "dev.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "Games overlap"):
            check_split_separation(load_split(self.root, "train"), load_split(self.root, "dev"))


if __name__ == "__main__":
    unittest.main()
