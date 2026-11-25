"""An inclusive two-minute cutoff must preserve parent row alignment and order."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_regular_season_features import prepare_long_stints as long_stints
from experiments.stints_regular_season_features.tests import test_prepare as fixtures


class LongStintPreparationTests(unittest.TestCase):
    def setUp(self):
        fixtures.RegularProfilePreparationTests.setUp(self)
        durations = {"train": [119.9, 120.], "dev": [120., 120.1], "test": [120.1, 119.9]}
        for number, split in enumerate(("train", "dev", "test")):
            seconds = np.asarray(durations[split], np.float32)
            audit = pd.read_parquet(self.data / f"{split}_audit.parquet")
            audit["duration_seconds"] = seconds
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            self.audits[split] = audit
            path = self.data / f"{split}.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["duration_seconds"] = seconds
            arrays["context"] = np.array([[number + .1, number + .25], [number + .2, number + .75]], np.float32)
            arrays["row_marker"] = np.array([number * 2, number * 2 + 1], np.int32)
            np.savez_compressed(path, **arrays)
        # Construct a complete parent, including the real frozen-feature and
        # missing-profile provenance. Only the normalization fit is mocked.
        fixtures.RegularProfilePreparationTests.build(self)
        self.parent = self.output
        self.filtered_output = self.parent.with_name("min120")
        self.expected_indices = {"train": np.array([1]), "dev": np.array([0, 1]), "test": np.array([0])}
        self.parent_audits = {split: pd.read_parquet(self.parent / f"{split}_audit.parquet")
                              for split in ("train", "dev", "test")}

    def build_long_stints(self):
        self.filtered_state = None
        self.filtered_vectors = None

        def refit(raw, requests, training_keys, plan):
            self.filtered_state = dict(
                feature_names=self.retained, training_unique_profiles=len(training_keys),
                impute_values=[-7., 1.], centers=[-7., 0.], scales=[2., 1.],
                observed_counts=[len(training_keys) - 1, len(training_keys)],
                missing_counts=[1, 0], clipping_bounds={self.retained[0]: [-20., -1.]},
            )
            self.filtered_vectors = {key: value.copy() for key, value in self.mapped_vectors.items() if key in requests}
            for key, vector in self.filtered_vectors.items():
                if key != self.missing_key:
                    vector[0] *= 2.
            return self.filtered_vectors, self.filtered_state

        with patch.object(long_stints, "profile_vectors", side_effect=refit) as fit:
            report = long_stints.run(self.parent, self.raw, self.filtered_output, self.feature_set, chunk_rows=1)
        return report, fit

    def test_exact_two_minutes_is_included_and_invalid_durations_are_rejected(self):
        audit = pd.DataFrame({"duration_seconds": [119.9, 120., 120.1, 240., 119.99999]})
        np.testing.assert_array_equal(long_stints.retained_rows(audit), [1, 2, 3])
        for invalid in (0., -1., np.nan, np.inf):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite and positive"):
                long_stints.retained_rows(pd.DataFrame({"duration_seconds": [120., invalid]}))

    def test_filter_is_inclusive_in_every_split_and_refits_retained_training_profiles(self):
        before = {path: path.read_bytes() for root in (self.data, self.parent, self.raw)
                  for path in root.rglob("*") if path.is_file()}
        report, fit = self.build_long_stints()
        selected_audits = [self.parent_audits[split].iloc[indices]
                           for split, indices in self.expected_indices.items()]
        expected_requests = fixtures.RegularProfilePreparationTests.expected_keys(selected_audits)
        expected_training = fixtures.RegularProfilePreparationTests.expected_keys([selected_audits[0]])
        self.assertEqual(fit.call_args.args[1], expected_requests)
        self.assertEqual(fit.call_args.args[2], expected_training)
        self.assertEqual(len(expected_training), 10)
        self.assertNotIn(("2020-21", "Regular Season", 11), expected_training)
        self.assertEqual(fit.call_args.args[3]["feature_names"], self.retained)
        self.assertEqual(fit.call_args.args[3]["missing_fraction_denominator"], 2)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["stint_policy"], "duration_gte")
        self.assertEqual(report["min_stint_seconds_inclusive"], 120.)
        self.assertEqual(report["filter_applies_to"], ["train", "dev", "test"])
        self.assertEqual(report["source_stints"], 6)
        self.assertEqual(report["retained_stints"], 4)
        self.assertEqual(report["excluded_stints"], 2)
        self.assertTrue(report["source_files_unchanged"])
        self.assertTrue(report["preprocessing_refit_on_unique_mapped_training_profiles"])
        self.assertTrue(report["parent_split_membership_and_relative_order_preserved"])
        observed_source_rows, observed_parent_positions = [], []
        for split, indices in self.expected_indices.items():
            source_audit = self.parent_audits[split]
            expected = source_audit.iloc[indices].reset_index(drop=True)
            actual = pd.read_parquet(self.filtered_output / f"{split}_audit.parquet")
            pd.testing.assert_frame_equal(actual.drop(columns=["array_index", "parent_array_index"]),
                                          expected.drop(columns=["array_index"]))
            np.testing.assert_array_equal(actual.array_index, np.arange(len(indices)))
            np.testing.assert_array_equal(actual.parent_array_index, indices)
            self.assertTrue(actual.duration_seconds.ge(120.).all())
            observed_source_rows.extend(actual.source_row_index.tolist())
            observed_parent_positions.extend(actual.shuffled_row_index.tolist())
            with np.load(self.parent / f"{split}.npz", allow_pickle=False) as old, \
                    np.load(self.filtered_output / f"{split}.npz", allow_pickle=False) as new:
                self.assertEqual(old.files, new.files)
                for name in old.files:
                    if name in {"home", "away"}:
                        expected_vectors = np.asarray([
                            [self.filtered_vectors[(row.season, "Regular Season", int(row[f"{name}_player_{slot}_id"]))]
                             for slot in range(1, 6)] for _, row in expected.iterrows()
                        ], np.float32)
                        np.testing.assert_array_equal(new[name], expected_vectors)
                    else:
                        np.testing.assert_array_equal(new[name], old[name][indices])
                        self.assertEqual(new[name].dtype, old[name].dtype)
            self.assertEqual(report["splits"][split]["rows"], len(indices))
        np.testing.assert_array_equal(observed_parent_positions, [1, 2, 3, 4])
        np.testing.assert_array_equal(observed_source_rows, [1, 4, 2, 0])
        np.testing.assert_array_equal(np.load(self.filtered_output / "shuffle_order.npy"), observed_source_rows)
        self.assertEqual((self.filtered_output / "parent_shuffle_order.npy").read_bytes(),
                         (self.parent / "shuffle_order.npy").read_bytes())
        expected_id = hashlib.sha256(np.asarray(observed_source_rows, dtype="<i8").tobytes()).hexdigest()
        summary = json.loads((self.filtered_output / "summary.json").read_text())
        self.assertEqual(summary["split_manifest_id"], expected_id)
        self.assertEqual(summary["split_policy"], "random_stint_once_subset")
        self.assertEqual(summary["counts"]["train"]["examples"], 1)
        self.assertEqual(summary["counts"]["dev"]["examples"], 2)
        self.assertEqual(summary["counts"]["test"]["examples"], 1)
        self.assertEqual(summary["stint_policy"], "duration_gte")
        self.assertEqual(summary["min_stint_seconds_inclusive"], 120.)
        self.assertNotIn("min_stint_seconds_exclusive", summary)
        self.assertEqual(json.loads((self.filtered_output / "preprocessing.json").read_text()), self.filtered_state)
        for path, expected_bytes in before.items():
            self.assertEqual(path.read_bytes(), expected_bytes)

    def test_relative_parent_order_is_preserved_when_archive_rows_are_renumbered(self):
        audit = self.parent_audits["dev"]
        selected = long_stints.subset_audit(audit, np.array([1]))
        self.assertEqual(selected.parent_array_index.tolist(), [1])
        self.assertEqual(selected.array_index.tolist(), [0])
        self.assertEqual(selected.source_row_index.tolist(), audit.source_row_index.iloc[[1]].tolist())
        self.assertEqual(selected.shuffled_row_index.tolist(), audit.shuffled_row_index.iloc[[1]].tolist())
        with self.assertRaisesRegex(ValueError, "already filtered"):
            long_stints.subset_audit(selected, np.array([0]))

    def test_existing_output_is_preserved(self):
        self.filtered_output.mkdir()
        sentinel = self.filtered_output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            self.build_long_stints()
        self.assertEqual(sentinel.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
