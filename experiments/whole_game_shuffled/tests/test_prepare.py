"""Game assignment, leakage controls and roster/overlap alignment checks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled.prepare import (
    FLAGS, KEYS, SPLITS, UNCHANGED_KEYS, fit_training_profiles, prepare_seed, shuffled_indices,
)


class ShuffledPreparationTests(unittest.TestCase):
    def test_distinct_reproducible_complete_game_assignments(self):
        counts = dict(train=7, dev=2, test=3)
        first = shuffled_indices(12, 42, counts)
        second = shuffled_indices(12, 42, counts)
        other = shuffled_indices(12, 43, counts)
        for split in SPLITS:
            np.testing.assert_array_equal(first[split], second[split])
            self.assertEqual(len(first[split]), counts[split])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(12))
        self.assertFalse(np.array_equal(first["train"], other["train"]))

    def test_invalid_assignment_contract_rejected(self):
        for counts, seed in [(dict(train=2, dev=1, test=1), 42),
                             (dict(train=3, dev=0, test=2), 42),
                             (dict(train=3, dev=1, test=1), True)]:
            with self.assertRaises(ValueError):
                shuffled_indices(5, seed, counts)

    def test_only_unique_training_profiles_affect_fitted_state(self):
        keys = pd.DataFrame([("S", "P", i) for i in range(1, 4)], columns=KEYS)
        raw = np.array([[0., 1., 0.], [2., 1., 0.], [10000., 1., 0.]])
        names = ["skill", *FLAGS]
        training_keys = [("S", "P", 1), ("S", "P", 1), ("S", "P", 2)]
        state, normalized, records = fit_training_profiles(raw, keys, training_keys, names, [FLAGS[0]])
        self.assertEqual(state["training_unique_profiles"], 2)
        self.assertEqual(len(records), 2)
        np.testing.assert_allclose(state["clipping_bounds"]["skill"], [.01, 1.99])
        changed = raw.copy()
        changed[2, 0] = -100000.
        other, _, _ = fit_training_profiles(changed, keys, training_keys, names, [FLAGS[0]])
        self.assertEqual(state, other)
        self.assertEqual(normalized[2, 0], normalized[1, 0])
        np.testing.assert_array_equal(raw[:, 0], [0, 2, 10000])

    def test_unknown_training_profile_rejected(self):
        keys = pd.DataFrame([("S", "P", 1)], columns=KEYS)
        with self.assertRaises(KeyError):
            fit_training_profiles(np.ones((1, 1)), keys, [("S", "P", 2)], ["skill"], [])

    def test_saved_tensors_keep_game_slot_and_exposure_alignment(self):
        n = 6
        games = pd.DataFrame(dict(game_id=[f"G{i}" for i in range(n)],
            source_cohort_index=np.arange(n), score=np.arange(n, dtype=np.float32) + 1))
        keys = pd.DataFrame([("S", "P", i + 1) for i in range(2*n)], columns=KEYS)
        raw = np.column_stack([np.arange(2*n), np.ones(2*n), np.zeros(2*n)]).astype(np.float32)
        slot_rows = []
        for i in range(n):
            for side, offset in [("home", 0), ("away", 1)]:
                slot_rows.append(dict(game_id=f"G{i}", season="S", season_type="P", player_id=2*i+offset+1,
                                      side=side, slot=0, minute_share=1., split="old", array_index=i))
        unchanged = {key: np.zeros((n, 2, 2), np.float32) for key in UNCHANGED_KEYS if key.endswith("coplay")}
        for key in unchanged:
            unchanged[key][:, 0, 0] = np.arange(n) + 10
        unchanged.update(home_weights=np.tile([1., 0.], (n, 1)).astype(np.float32),
                         away_weights=np.tile([1., 0.], (n, 1)).astype(np.float32),
                         score=np.arange(n, dtype=np.float32) + 1)
        bundle = dict(games=games, slots=pd.DataFrame(slot_rows), keys=keys, raw=raw, names=["skill", *FLAGS],
                      binary=[FLAGS[0]], unchanged=unchanged, counts=dict(train=4, dev=1, test=1),
                      quality={}, manifest={"feature_names": ["skill", *FLAGS]}, source_dir=Path("/source"), source_sha256={})
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "seed_42"
            result = prepare_seed(bundle, destination, 42)
            self.assertEqual(result["counts"], bundle["counts"])
            assigned = []
            for split in SPLITS:
                positions = np.load(destination / f"{split}_source_indices.npy")
                assigned.extend(positions.tolist())
                audit = pd.read_parquet(destination / f"{split}_audit.parquet")
                np.testing.assert_array_equal(audit.source_cohort_index, positions)
                with np.load(destination / f"{split}.npz") as archive:
                    for key in UNCHANGED_KEYS:
                        np.testing.assert_array_equal(archive[key], unchanged[key][positions])
                    for side in ["home", "away"]:
                        np.testing.assert_array_equal(archive[side][:, 1], 0)
                        self.assertTrue(np.isfinite(archive[side]).all())
            self.assertEqual(sorted(assigned), list(range(n)))
            state = json.loads((destination / "preprocessing.json").read_text())
            self.assertEqual(state["training_unique_profiles"], 8)
            with self.assertRaises(ValueError):
                prepare_seed(bundle, destination, 42)


if __name__ == "__main__":
    unittest.main()
