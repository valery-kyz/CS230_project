"""Synthetic checks for point-difference labels and preserved stint assignments."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_attention_regression.data import check_audit_split_separation, check_split_separation, load_split
from unittest.mock import patch


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.arrays = dict(home=np.arange(45, dtype=np.float32).reshape(3, 5, 3),
                           away=np.ones((3, 5, 3), dtype=np.float32),
                           margin=np.array([-3., 0., 4.], dtype=np.float32),
                           duration_seconds=np.array([.1, 30., 180.], dtype=np.float32),
                           target=np.ones(3, dtype=np.float32))
        self.audit = pd.DataFrame(dict(game_id=["game1", "game1", "game2"],
            stint_id=["stint1", "stint2", "stint1"], game_date=["2021-01-01"] * 2 + ["2021-01-02"],
            array_index=[0, 1, 2], split=["train"] * 3, home_points=[0, 0, 6], away_points=[3, 0, 2],
            duration_seconds=[.1, 30., 180.], start_period=[1, 4, 5], start_seconds_remaining=[720., 300., 150.],
            start_home_points=[0, 100, 120], start_away_points=[0, 70, 121], starters_on_court=[10., 0., 2.]))
        self.summary = dict(stint_policy="all", source_stints=3, retained_stints=3, excluded_stints=0,
                            counts={"train": {"examples": 3}})
        self.save()

    def save(self):
        np.savez(self.directory / "train.npz", **self.arrays)
        self.audit.to_parquet(self.directory / "train_audit.parquet", index=False)
        (self.directory / "summary.json").write_text(json.dumps(self.summary))

    def load(self):
        return load_split(self.directory, "train", feature_count=3)

    def make_random_dataset(self):
        permutation = np.array([2, 0, 5, 1, 8, 3, 7, 6, 4], dtype="<i8")
        originals = []
        for block, split in enumerate(("train", "dev", "test")):
            audit = self.audit.copy()
            audit["game_id"] = [f"source{block}_{value}" for value in audit.game_id]
            audit["game_date"] = pd.to_datetime(audit.game_date).to_numpy(dtype="datetime64[ns]") + np.timedelta64(30 * block, "D")
            audit["source_split"] = split
            audit["source_array_index"] = np.arange(3)
            audit["source_row_index"] = block * 3 + np.arange(3)
            originals.append(audit)
        full = pd.concat(originals, ignore_index=True)
        self.summary.update(split_policy="random_stint_once", split_seed=43, shuffle_once=True,
                            split_manifest_id=hashlib.sha256(permutation.tobytes()).hexdigest(), training_order="fixed",
                            source_stints=9, retained_stints=9,
                            counts={name: {"examples": 3} for name in ("train", "dev", "test")})
        for block, split in enumerate(("train", "dev", "test")):
            source_rows = permutation[block * 3:(block + 1) * 3]
            audit = full.iloc[source_rows].reset_index(drop=True).copy()
            audit["split"] = split
            audit["array_index"] = np.arange(3)
            audit["shuffled_row_index"] = block * 3 + np.arange(3)
            audit.to_parquet(self.directory / f"{split}_audit.parquet", index=False)
            arrays = {name: np.concatenate([value] * 3, axis=0)[source_rows] for name, value in self.arrays.items()}
            np.savez(self.directory / f"{split}.npz", **arrays)
        (self.directory / "summary.json").write_text(json.dumps(self.summary))
        return permutation

    def test_retains_every_row_and_uses_signed_point_differences(self):
        # No dev/test files exist: loading train must not read another partition.
        data = self.load()
        self.assertEqual(len(data), 3)
        self.assertEqual(data.target.shape, (3, 1))
        np.testing.assert_array_equal(data.target[:, 0], [-3., 0., 4.])
        np.testing.assert_array_equal(data.features["home"], self.arrays["home"])
        np.testing.assert_array_equal(data.metadata["duration_seconds"], self.arrays["duration_seconds"])
        np.testing.assert_array_equal(data.metadata["start_score_margin"], [0., 30., -1.])
        self.assertTrue(all(value.shape == (3,) and value.dtype == np.float32 for value in data.metadata.values()))
        self.assertEqual(data.target.dtype, np.float32)
        self.assertEqual(data.game_ids.tolist(), ["game1", "game1", "game2"])

    def test_legacy_classification_target_is_optional_and_ignored(self):
        del self.arrays["target"]
        self.save()
        np.testing.assert_array_equal(self.load().target[:, 0], [-3., 0., 4.])

    def test_rejects_filtered_dataset(self):
        self.summary["stint_policy"] = "filtered"
        self.save()
        with self.assertRaisesRegex(ValueError, "all-stints"):
            self.load()

    def test_rejects_misaligned_audit(self):
        self.audit = self.audit.iloc[[1, 0, 2]]
        self.save()
        with self.assertRaisesRegex(ValueError, "array_index"):
            self.load()

    def test_rejects_wrong_point_difference_or_duration(self):
        for field in ("margin", "duration_seconds"):
            with self.subTest(field=field):
                original = self.arrays[field].copy()
                self.arrays[field][0] += 1.
                self.save()
                with self.assertRaisesRegex(ValueError, "differs from audit"):
                    self.load()
                self.arrays[field] = original

    def test_rejects_missing_or_invalid_weighting_metadata(self):
        for column, value in (("duration_seconds", 0.), ("starters_on_court", np.nan),
                              ("starters_on_court", 2.5), ("starters_on_court", 11.),
                              ("start_period", 0.), ("start_seconds_remaining", 721.)):
            with self.subTest(column=column, value=value):
                original = self.audit[column].copy()
                self.audit.loc[0, column] = value
                self.save()
                with self.assertRaises(ValueError):
                    self.load()
                self.audit[column] = original

    def test_rejects_row_loss_or_incorrect_summary_counts(self):
        self.summary["counts"]["train"]["examples"] = 2
        self.save()
        with self.assertRaisesRegex(ValueError, "summary example count"):
            self.load()
        self.summary["counts"]["train"]["examples"] = 3
        self.audit = self.audit.iloc[:2]
        self.save()
        with self.assertRaisesRegex(ValueError, "row counts"):
            self.load()

    def test_rejects_duplicate_or_missing_assignments(self):
        self.audit.loc[1, "stint_id"] = "stint1"
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate game/stint"):
            self.load()
        self.audit.loc[1, "stint_id"] = "stint2"
        self.audit.loc[1, "game_date"] = None
        self.save()
        with self.assertRaisesRegex(ValueError, "missing game, stint or date"):
            self.load()

    def test_split_separation_accepts_only_disjoint_games_and_strict_dates(self):
        train = self.load()
        dev = replace(train, split="dev", game_ids=np.array(["game3", "game3", "game4"]),
                      dates=train.dates + np.timedelta64(10, "D"))
        check_split_separation(train, dev)
        with self.assertRaisesRegex(ValueError, "Games overlap"):
            check_split_separation(train, replace(dev, game_ids=train.game_ids))
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            check_split_separation(train, replace(dev, dates=train.dates))
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            check_split_separation(dev, train)

    def test_explicit_random_policy_accepts_shared_games_and_unsorted_dates(self):
        permutation = self.make_random_dataset()
        splits = [load_split(self.directory, name, feature_count=3) for name in ("train", "dev", "test")]
        self.assertTrue(set(splits[0].game_ids) & set(splits[1].game_ids))
        self.assertTrue(np.any(splits[0].dates[:-1] > splits[0].dates[1:]))
        np.testing.assert_array_equal(splits[0].target[:, 0], [4., -3., 4.])
        np.testing.assert_array_equal(np.concatenate([split.source_row_indices for split in splits]), permutation)
        check_split_separation(*splits)

    def test_random_policy_requires_complete_explicit_metadata(self):
        self.make_random_dataset()
        original = self.summary.copy()
        for field, value in (("shuffle_once", False), ("training_order", "reshuffle"),
                              ("split_seed", 43.5), ("split_manifest_id", None), ("split_policy", "unknown")):
            with self.subTest(field=field):
                changed = original | {field: value}
                (self.directory / "summary.json").write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    self.load()
        without_policy = {key: value for key, value in original.items() if key != "split_policy"}
        (self.directory / "summary.json").write_text(json.dumps(without_policy))
        with self.assertRaisesRegex(ValueError, "chronological"):
            self.load()

    def test_random_policy_rejects_inconsistent_source_and_shuffle_indices(self):
        self.make_random_dataset()
        path = self.directory / "train_audit.parquet"
        original = pd.read_parquet(path)
        for field in ("source_row_index", "shuffled_row_index"):
            with self.subTest(field=field):
                audit = original.copy()
                audit.loc[0, field] += 1
                audit.to_parquet(path, index=False)
                with self.assertRaises(ValueError):
                    self.load()

    def test_random_partitions_must_have_disjoint_stints_and_source_rows(self):
        self.make_random_dataset()
        train, dev = [load_split(self.directory, name, feature_count=3) for name in ("train", "dev")]
        with self.assertRaisesRegex(ValueError, "Stint identities overlap"):
            check_split_separation(train, replace(dev, game_ids=train.game_ids, stint_ids=train.stint_ids))
        with self.assertRaisesRegex(ValueError, "Source rows overlap"):
            check_split_separation(train, replace(dev, source_row_indices=train.source_row_indices))
        with self.assertRaisesRegex(ValueError, "manifests differ"):
            check_split_separation(train, replace(dev, split_manifest_id="f" * 64))

    def test_full_random_manifest_checks_permutation_from_audits_without_tensors(self):
        self.make_random_dataset()
        with patch("experiments.stints_attention_regression.data.np.load", side_effect=AssertionError("No tensor reads")):
            check_audit_split_separation(self.directory)
            self.summary["split_manifest_id"] = "0" * 64
            (self.directory / "summary.json").write_text(json.dumps(self.summary))
            with self.assertRaisesRegex(ValueError, "permutation differs"):
                check_audit_split_separation(self.directory)


if __name__ == "__main__":
    unittest.main()
