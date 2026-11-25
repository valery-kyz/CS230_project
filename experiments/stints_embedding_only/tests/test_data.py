"""Identity and split validation without any player-stat tensor archives."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_embedding_only import data


class DataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
                            filter_applies_to=["train", "dev", "test"], source_stints=8,
                            retained_stints=6, excluded_stints=2, split_policy="chronological",
                            counts={name: {"examples": 2} for name in ("train", "dev", "test")})
        self.write_summary()
        for index, split in enumerate(("train", "dev", "test")):
            audit = pd.DataFrame(dict(
                game_id=[f"{split}-game-1", f"{split}-game-2"], stint_id=["stint-1", "stint-2"], split=[split, split],
                game_date=[f"202{index + 1}-01-01", f"202{index + 1}-02-01"], array_index=[0, 1],
                season=[f"202{index}-2{index + 1}", f"202{index + 1}-2{index + 2}"],
                home_points=[6, 3], away_points=[4, 3], margin=[2, 0], duration_seconds=[60., 120.],
                start_home_points=[10, 12], start_away_points=[9, 12], start_period=[1, 2],
                start_seconds_remaining=[600., 600.], starters_on_court=[10, 8],
            ))
            # Reverse teams in the second stint: identities are stable across
            # both sides, lineup positions, seasons and games.
            for slot, column in enumerate(data.PLAYER_COLUMNS):
                audit[column] = [slot + 1, (slot + 5) % 10 + 1]
            if split == "dev":
                audit.loc[0, "away_player_5_id"] = 11
            self.write_audit(split, audit)
        self.vocabulary = data.build_vocabulary(self.directory)

    def write_summary(self):
        (self.directory / "summary.json").write_text(json.dumps(self.summary))

    def read_audit(self, split="train"):
        return pd.read_parquet(self.directory / f"{split}_audit.parquet")

    def write_audit(self, split, audit):
        audit.to_parquet(self.directory / f"{split}_audit.parquet", index=False)

    def test_loads_no_npz_and_exposes_only_ids_and_duration(self):
        with patch("numpy.load", side_effect=AssertionError("No NPZ access allowed")):
            split = data.load_split(self.directory, "train", self.vocabulary)
        self.assertEqual(set(split.features), {"home_ids", "away_ids", "minutes"})
        self.assertEqual(split.features["home_ids"].dtype, np.int32)
        self.assertEqual(split.features["minutes"].dtype, np.float32)
        np.testing.assert_array_equal(split.features["minutes"], [[1.], [2.]])
        np.testing.assert_array_equal(split.target, [[6., 4.], [3., 3.]])
        self.assertEqual(split.target.dtype, np.float32)
        self.assertEqual(len(split), 2)

    def test_train_only_vocabulary_preserves_ids_across_seasons_and_sides(self):
        self.assertNotIn("11", self.vocabulary)
        train = data.load_split(self.directory, "train", self.vocabulary)
        dev = data.load_split(self.directory, "dev", self.vocabulary)
        self.assertEqual(train.features["home_ids"][0, 0], train.features["away_ids"][1, 0])
        self.assertEqual(train.features["home_ids"][0, 0], dev.features["home_ids"][0, 0])
        self.assertEqual(dev.features["away_ids"][0, 4], 0)
        self.assertEqual(set(self.vocabulary.values()), set(range(1, 11)))

    def test_context_uses_starting_metadata_without_tensor_access(self):
        with patch("numpy.load", side_effect=AssertionError("No NPZ access allowed")):
            split = data.load_split(self.directory, "train", self.vocabulary, use_context=True)
        self.assertEqual(set(split.features), {"home_ids", "away_ids", "minutes", "context"})
        self.assertEqual(split.features["context"].shape, (2, 6))
        np.testing.assert_allclose(split.features["context"][0], [.05, 2 / 48., 1., 0., .05 * 2 / 48., 0.])
        audit = self.read_audit()
        audit.loc[0, "home_points"] = 40
        audit.loc[0, "margin"] = 36
        self.write_audit("train", audit)
        changed = data.load_split(self.directory, "train", self.vocabulary, use_context=True)
        np.testing.assert_array_equal(split.features["context"], changed.features["context"])

    def test_chronological_split_separation(self):
        splits = [data.load_split(self.directory, name, self.vocabulary) for name in ("train", "dev", "test")]
        data.check_split_separation(*splits)
        data.check_audit_split_separation(self.directory)
        audit = self.read_audit("dev")
        audit.loc[0, "game_id"] = "train-game-1"
        self.write_audit("dev", audit)
        with self.assertRaises(ValueError):
            data.check_split_separation(splits[0], data.load_split(self.directory, "dev", self.vocabulary))

    def test_requires_the_same_inclusive_sixty_second_policy(self):
        for cutoff in (59., 61., None):
            self.summary["min_stint_seconds_inclusive"] = cutoff
            self.write_summary()
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                data.load_split(self.directory, "train", self.vocabulary)

    def test_rejects_invalid_points_duration_identity_and_order(self):
        original = self.read_audit()
        for column, value in (("home_points", -.1), ("away_points", 2.5), ("home_points", np.inf),
                              ("duration_seconds", 59.999), ("duration_seconds", np.nan),
                              ("home_player_1_id", 2), ("home_player_1_id", .5),
                              ("array_index", 1), ("margin", 17)):
            audit = original.copy()
            audit[column] = audit[column].astype(np.float64)
            audit.loc[0, column] = value
            self.write_audit("train", audit)
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                data.load_split(self.directory, "train", self.vocabulary)

    def test_rejects_summary_count_and_nonchronological_dates(self):
        self.summary["counts"]["train"]["examples"] = 3
        self.write_summary()
        with self.assertRaises(ValueError):
            data.load_split(self.directory, "train", self.vocabulary)
        self.summary["counts"]["train"]["examples"] = 2
        self.write_summary()
        audit = self.read_audit()
        audit["game_date"] = ["2021-02-01", "2021-01-01"]
        self.write_audit("train", audit)
        with self.assertRaises(ValueError):
            data.load_split(self.directory, "train", self.vocabulary)

    def test_random_subset_keeps_parent_provenance(self):
        order = np.random.default_rng(43).permutation(9)
        retained_positions = np.array([0, 2, 3, 5, 6, 8])
        retained_sources = order[retained_positions]
        digest = lambda values: hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
        self.summary.update(split_policy="random_stint_once_subset", shuffle_once=True, training_order="fixed",
                            split_seed=43, source_stints=9, excluded_stints=3,
                            parent_counts={name: {"examples": 3} for name in ("train", "dev", "test")},
                            parent_split_manifest_id=digest(order), split_manifest_id=digest(retained_sources))
        self.write_summary()
        names = np.array(["train", "dev", "test"])
        for index, name in enumerate(names):
            audit = self.read_audit(name)
            source = retained_sources[index * 2:index * 2 + 2]
            audit["split"] = name
            audit["source_row_index"] = source
            audit["source_split"] = names[source // 3]
            audit["source_array_index"] = source % 3
            audit["shuffled_row_index"] = retained_positions[index * 2:index * 2 + 2]
            # Random partitions deliberately need not have sorted dates.
            audit["game_date"] = ["2023-02-01", "2021-01-01"]
            self.write_audit(name, audit)
        splits = [data.load_split(self.directory, name, self.vocabulary) for name in names]
        data.check_split_separation(*splits)
        data.check_audit_split_separation(self.directory)
        np.testing.assert_array_equal(splits[0].source_row_indices, retained_sources[:2])
        self.assertEqual(splits[0].retained_count, 6)
        audit = self.read_audit("train")
        audit.loc[0, "source_array_index"] = (int(audit.loc[0, "source_array_index"]) + 1) % 3
        self.write_audit("train", audit)
        with self.assertRaises(ValueError):
            data.load_split(self.directory, "train", self.vocabulary)


if __name__ == "__main__":
    unittest.main()
