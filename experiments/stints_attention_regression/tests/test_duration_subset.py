"""Inclusive-duration boundaries and one-time-shuffle subset provenance."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_attention_regression.data import (
    check_audit_split_separation, check_split_separation, load_split, validate_stint_policy,
)
from experiments.stints_regular_season_features.prepare_long_stints import retained_rows, subset_audit


class DurationSubsetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        parent_order = np.array([3, 0, 7, 5, 1, 8, 10, 4, 2, 11, 6, 9], dtype="<i8")
        retained_positions = np.array([0, 2, 4, 6, 8, 10])
        self.summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=120.,
            filter_applies_to=["train", "dev", "test"], split_policy="random_stint_once_subset",
            split_seed=43, shuffle_once=True, training_order="fixed", source_stints=12,
            retained_stints=6, excluded_stints=6,
            parent_counts={name: {"examples": 4} for name in ("train", "dev", "test")},
            counts={name: {"examples": 2} for name in ("train", "dev", "test")},
            parent_split_manifest_id=hashlib.sha256(parent_order.tobytes()).hexdigest(),
            split_manifest_id=hashlib.sha256(parent_order[retained_positions].tobytes()).hexdigest())
        self.audits, self.arrays = {}, {}
        for block, split in enumerate(("train", "dev", "test")):
            positions = np.array([block * 4, block * 4 + 2])
            source_rows = parent_order[positions]
            margins = (source_rows % 3 - 1).astype(np.float32)
            audit = pd.DataFrame(dict(game_id=["shared_game"] * 2,
                stint_id=[f"stint_{index}" for index in source_rows],
                game_date=[f"2021-01-{index + 1:02d}" for index in source_rows], split=[split] * 2,
                array_index=[0, 1], parent_array_index=[0, 2], source_row_index=source_rows,
                source_split=[("train", "dev", "test")[index // 4] for index in source_rows],
                source_array_index=source_rows % 4, shuffled_row_index=positions,
                duration_seconds=[120., 121.], home_points=np.maximum(margins, 0),
                away_points=np.maximum(-margins, 0), start_home_points=[100, 100],
                start_away_points=[90, 90], start_period=[4, 4], start_seconds_remaining=[600., 600.],
                starters_on_court=[10., 10.]))
            arrays = dict(home=np.zeros((2, 5, 3), np.float32), away=np.ones((2, 5, 3), np.float32),
                          margin=margins, target=np.where(margins > 0, 1., np.where(margins < 0, 0., .5)).astype(np.float32),
                          duration_seconds=np.array([120., 121.], np.float32))
            self.audits[split], self.arrays[split] = audit, arrays
            self.save_split(split)
        self.save_summary()

    def save_summary(self, summary=None):
        (self.directory / "summary.json").write_text(json.dumps(self.summary if summary is None else summary))

    def save_split(self, split):
        self.audits[split].to_parquet(self.directory / f"{split}_audit.parquet", index=False)
        np.savez(self.directory / f"{split}.npz", **self.arrays[split])

    def load(self, split):
        return load_split(self.directory, split, feature_count=3)

    def test_exactly_120_seconds_is_retained_in_every_partition(self):
        np.testing.assert_array_equal(retained_rows(pd.DataFrame({"duration_seconds": [119.9, 120., 120.1]})), [1, 2])
        splits = [self.load(name) for name in ("train", "dev", "test")]
        for split in splits:
            np.testing.assert_array_equal(split.metadata["duration_seconds"], [120., 121.])
        check_split_separation(*splits)
        self.assertEqual(validate_stint_policy(self.summary), 120.)

    def test_below_120_is_rejected_even_when_audit_and_array_agree(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                self.audits[split].loc[0, "duration_seconds"] = 119.9
                self.arrays[split]["duration_seconds"][0] = 119.9
                self.save_split(split)
                with self.assertRaisesRegex(ValueError, "duration"):
                    self.load(split)

    def test_subset_manifest_covers_retained_rows_without_requiring_all_parent_rows(self):
        with patch("experiments.stints_attention_regression.data.np.load", side_effect=AssertionError("No tensor reads")):
            check_audit_split_separation(self.directory)
            self.save_summary(self.summary | {"split_manifest_id": self.summary["parent_split_manifest_id"]})
            with self.assertRaisesRegex(ValueError, "permutation differs"):
                check_audit_split_separation(self.directory)

    def test_subset_must_preserve_parent_split_ranges_and_relative_order(self):
        for split, indices in (("train", [2, 0]), ("dev", [0, 6])):
            with self.subTest(split=split):
                original = self.audits[split]["shuffled_row_index"].copy()
                self.audits[split]["shuffled_row_index"] = indices
                self.save_split(split)
                with self.assertRaisesRegex(ValueError, "parent split and one-time order"):
                    check_audit_split_separation(self.directory)
                self.audits[split]["shuffled_row_index"] = original
                self.save_split(split)

    def test_subset_stints_and_source_rows_cannot_overlap_across_partitions(self):
        train, dev = [self.load(name) for name in ("train", "dev")]
        with self.assertRaisesRegex(ValueError, "Source rows overlap"):
            check_split_separation(train, replace(dev, source_row_indices=train.source_row_indices))
        with self.assertRaisesRegex(ValueError, "Stint identities overlap"):
            check_split_separation(train, replace(dev, game_ids=train.game_ids, stint_ids=train.stint_ids))

    def test_subset_requires_parent_counts_hash_and_all_split_cutoff_metadata(self):
        for changed in ({"parent_counts": {}}, {"parent_split_manifest_id": None},
                        {"parent_split_manifest_id": "g" * 64}, {"filter_applies_to": ["train", "dev"]},
                        {"excluded_stints": 5}, {"min_stint_seconds_inclusive": None}):
            with self.subTest(changed=changed):
                self.save_summary(self.summary | changed)
                with self.assertRaises(ValueError):
                    self.load("train")
        # The earlier all-stints policy remains valid and imposes no cutoff.
        self.assertIsNone(validate_stint_policy(dict(stint_policy="all", source_stints=12,
                                                     retained_stints=12, excluded_stints=0)))

    def test_parent_array_indices_are_preserved_when_arrays_are_renumbered(self):
        original = pd.DataFrame(dict(array_index=[0, 1, 2, 3], duration_seconds=[120., 60., 121., 30.],
                                     shuffled_row_index=[8, 9, 10, 11]))
        selected = subset_audit(original, retained_rows(original))
        np.testing.assert_array_equal(selected.array_index, [0, 1])
        np.testing.assert_array_equal(selected.parent_array_index, [0, 2])
        np.testing.assert_array_equal(selected.shuffled_row_index, [8, 10])


if __name__ == "__main__":
    unittest.main()
