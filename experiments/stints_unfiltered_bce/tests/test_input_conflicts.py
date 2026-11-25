"""Exact model-input grouping, empirical bounds, and row-weighted overlap."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_unfiltered_bce import input_conflicts


class IdentityGroupingTests(unittest.TestCase):
    def test_actual_vectors_and_permutations_merge_but_home_away_stays_ordered(self):
        profiles = np.random.default_rng(3).normal(size=(20, 507)).astype(np.float32)
        profiles[10:20] = profiles[:10]
        home = np.array([[0, 1, 2, 3, 4], [4, 2, 0, 3, 1], [10, 11, 12, 13, 14],
                         [5, 6, 7, 8, 9]], np.int64)
        away = np.array([[5, 6, 7, 8, 9], [9, 7, 6, 8, 5], [15, 16, 17, 18, 19],
                         [0, 1, 2, 3, 4]], np.int64)
        keys, identities, unique_profiles = input_conflicts.identity_groups(profiles, home, away)
        self.assertEqual(unique_profiles, 10)
        self.assertEqual(len(keys), 2)
        self.assertEqual(identities[0], identities[1])
        self.assertEqual(identities[0], identities[2])
        self.assertNotEqual(identities[0], identities[3])

    def test_invalid_indices_and_nonfinite_vectors_raise(self):
        profiles = np.zeros((10, 507), np.float32)
        home = np.arange(5, dtype=np.int64)[None]
        away = np.arange(5, 10, dtype=np.int64)[None]
        with self.assertRaises(ValueError):
            input_conflicts.identity_groups(profiles, home.astype(float), away)
        with self.assertRaises(ValueError):
            input_conflicts.identity_groups(profiles, home, away + 1)
        profiles[0, 0] = np.nan
        with self.assertRaises(ValueError):
            input_conflicts.identity_groups(profiles, home, away)


class EmpiricalBoundsTests(unittest.TestCase):
    def test_mixed_soft_labels_have_group_entropy_floor_and_decisive_errors(self):
        identities = np.array([0, 0, 0, 0, 1, 2], np.int64)
        target = np.array([0., .5, 1., 1., .5, 1.])
        score, counts = input_conflicts.group_statistics(identities, target, number_of_groups=5)
        np.testing.assert_array_equal(counts[0], [1, 1, 2])
        self.assertEqual(score["unique_input_groups"], 3)
        self.assertEqual(score["singleton_groups"], 2)
        self.assertEqual(score["repeated_groups"], 1)
        self.assertEqual(score["rows_in_repeated_groups"], 4)
        self.assertEqual(score["mixed_target_groups"], 1)
        self.assertEqual(score["win_loss_conflict_groups"], 1)
        self.assertEqual(score["rows_in_win_loss_conflict_groups"], 4)
        self.assertEqual(score["decisive_examples"], 4)
        self.assertEqual(score["unavoidable_decisive_errors"], 1)
        self.assertAlmostEqual(score["empirical_decisive_accuracy_upper_bound"], .75)
        p = .625
        entropy = -p*math.log(p) - (1-p)*math.log(1-p)
        self.assertAlmostEqual(score["empirical_bce_infimum"], (4*entropy + math.log(2))/6)
        self.assertAlmostEqual(score["tie_only_bce_infimum"], 2*math.log(2)/6)

    def test_tie_variation_and_binary_conflicts_are_distinct(self):
        score, _ = input_conflicts.group_statistics(np.array([0, 0, 1, 1]), np.array([0., .5, .5, .5]), 2)
        self.assertEqual(score["mixed_target_groups"], 1)
        self.assertEqual(score["win_loss_conflict_groups"], 0)
        self.assertEqual(score["unavoidable_decisive_errors"], 0)
        self.assertEqual(score["empirical_decisive_accuracy_upper_bound"], 1.)
        only_ties, _ = input_conflicts.group_statistics(np.array([0, 0]), np.array([.5, .5]), 1)
        self.assertIsNone(only_ties["empirical_decisive_accuracy_upper_bound"])
        self.assertAlmostEqual(only_ties["empirical_bce_infimum"], math.log(2))

    def test_overlap_is_row_weighted_and_counts_distinct_groups_separately(self):
        _, train = input_conflicts.group_statistics(np.array([0, 0, 2]), np.array([0., 1., .5]), 4)
        ids = np.array([0, 0, 0, 1, 2], np.int64)
        _, counts = input_conflicts.group_statistics(ids, np.array([0., .5, 1., 1., 0.]), 4)
        score = input_conflicts.overlap_statistics(ids, counts, train)
        self.assertEqual(score["rows_with_input_seen_in_training"], 4)
        self.assertEqual(score["rows_with_input_unseen_in_training"], 1)
        self.assertEqual(score["fraction_rows_seen_in_training"], .8)
        self.assertEqual(score["unique_input_groups"], 3)
        self.assertEqual(score["unique_input_groups_seen_in_training"], 2)


class ConflictAuditIntegrationTests(unittest.TestCase):
    def test_three_prepared_partitions_keep_all_rows_without_source_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "outputs"
            profiles = np.random.default_rng(8).normal(size=(50, 507)).astype(np.float32)
            names = [f"feature_{i}" for i in range(507)]
            pairs = [(0, 5), (5, 0), (10, 15), (20, 25), (30, 35)]
            groups = dict(train=[0, 0, 1, 2], dev=[0, 3, 3, 1], test=[0, 2, 4, 4])
            labels = dict(train=[1., 0., .5, 1.], dev=[.5, 0., 1., 1.], test=[1., 0., .5, .5])
            for seed in (42, 43, 44):
                directory = data / f"seed_{seed}"
                directory.mkdir(parents=True)
                np.save(directory / "profiles.npy", profiles)
                (directory / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
                (directory / "preprocessing.json").write_text(json.dumps(dict(feature_names=names, clip_percentiles=[3., 97.])))
                for offset, split in enumerate(("train", "dev", "test")):
                    indices = groups[split]
                    np.savez_compressed(directory / f"{split}.npz",
                        home_indices=np.array([np.arange(pairs[i][0], pairs[i][0]+5) for i in indices], np.int64),
                        away_indices=np.array([np.arange(pairs[i][1], pairs[i][1]+5) for i in indices], np.int64),
                        target=np.array(labels[split], np.float32),
                        row_indices=np.arange(4*offset, 4*offset+4, dtype=np.int64))
            summaries = input_conflicts.run_audit(data, output)
            self.assertEqual(len(summaries), 3)
            for summary in summaries:
                self.assertEqual(summary["all_stints"]["examples"], 12)
                self.assertEqual(summary["all_stints"]["unique_input_groups"], 5)
                self.assertEqual(summary["partitions"]["train"]["unavoidable_decisive_errors"], 1)
                for split in ("dev", "test"):
                    self.assertEqual(summary["overlap_with_training"][split]["fraction_rows_seen_in_training"], .5)
                with np.load(output / f"seed_{summary['seed']}" / "assignments.npz") as assignments:
                    np.testing.assert_array_equal(np.sort(assignments["source_row_indices"]), np.arange(12))
            self.assertTrue((output / "RESULTS.md").is_file())
            self.assertTrue(json.loads((output / "summary.json").read_text())["bounds_are_empirical_not_generalization_ceilings"])
            # Disjoint but incomplete source coverage must not silently pass.
            path = data / "seed_42/test.npz"
            with np.load(path) as archive:
                changed = {key: archive[key] for key in archive.files}
            changed["row_indices"][-1] = 12
            np.savez_compressed(path, **changed)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                input_conflicts.run_audit(data, root / "bad_output", seeds=(42,))


if __name__ == "__main__":
    unittest.main()
