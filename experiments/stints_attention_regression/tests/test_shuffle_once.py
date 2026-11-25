"""One saved permutation must align every stint field and the refitted players."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_attention_regression import shuffle_once
from experiments.stints_attention_regression.tests import test_rebuild_features as fixtures


class ShuffleOnceTests(unittest.TestCase):
    def setUp(self):
        # Reuse only fixture construction, without inheriting rebuild tests.
        fixtures.RebuildFeaturesTests.setUp(self)
        self.original_arrays = {}
        margins = [-3., 0., 2., -1., 4., 1.]
        for number, split in enumerate(("train", "dev", "test")):
            indices = np.arange(number * 2, number * 2 + 2)
            path = self.data / f"{split}.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["margin"] = np.array([margins[index] for index in indices], np.float32)
            arrays["target"] = np.where(arrays["margin"] > 0, 1., np.where(arrays["margin"] < 0, 0., .5)).astype(np.float32)
            arrays["context"] = np.column_stack((100 + indices, indices + .25)).astype(np.float32)
            # Unknown numeric members must receive the same row permutation,
            # while preserving their dtype and remaining dimensions.
            arrays["row_marker"] = np.column_stack((indices, -indices)).astype(np.int32)
            np.savez_compressed(path, **arrays)
            self.original_arrays[split] = arrays
            audit = self.audits[split].copy()
            audit["home_points"] = np.maximum(arrays["margin"], 0).astype(np.int64)
            audit["away_points"] = np.maximum(-arrays["margin"], 0).astype(np.int64)
            audit["metadata_marker"] = indices + 0.125
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            self.audits[split] = audit
        self.concatenated_audit = pd.concat(list(self.audits.values()), ignore_index=True)

    @staticmethod
    def profile_keys(audit):
        return {
            (row.season, row.season_type, int(row[f"{side}_player_{slot}_id"]))
            for _, row in audit.iterrows()
            for side in ("home", "away") for slot in range(1, 6)
        }

    def build(self, output=None, seed=43):
        self.fitted_states = []

        def refit(raw, requests, training_keys, plan):
            state = copy.deepcopy(self.new_state)
            state["training_unique_profiles"] = len(training_keys)
            self.fitted_states.append(state)
            return self.vectors, state

        with patch.object(shuffle_once, "profile_vectors", side_effect=refit) as fit:
            report = shuffle_once.run(self.data, self.raw, output or self.output, seed=seed, chunk_rows=1)
        return report, fit

    def source_snapshot(self):
        return {path: path.read_bytes() for root in (self.data, self.raw) for path in root.rglob("*") if path.is_file()}

    def test_global_permutation_preserves_all_rows_and_fields_and_refits_new_train_keys(self):
        before = self.source_snapshot()
        report, fit = self.build()
        order = np.random.default_rng(43).permutation(6).astype("<i8")
        expected_id = hashlib.sha256(order.tobytes()).hexdigest()
        np.testing.assert_array_equal(np.load(self.output / "shuffle_order.npy", allow_pickle=False), order)
        np.testing.assert_array_equal(np.sort(order), np.arange(6))
        self.assertEqual(report["status"], "complete")
        self.assertTrue(report["each_source_row_exactly_once"])
        self.assertTrue(report["source_files_unchanged"])
        self.assertTrue(report["preprocessing_refit_on_new_training_profiles"])
        self.assertEqual(report["retained_stints"], 6)
        self.assertEqual(report["excluded_stints"], 0)
        self.assertEqual(report["split_manifest_id"], expected_id)
        expected_training = self.profile_keys(self.concatenated_audit.iloc[order[:2]])
        self.assertNotEqual(expected_training, self.profile_keys(self.audits["train"]))
        self.assertEqual(fit.call_args.args[1], self.profile_keys(self.concatenated_audit))
        self.assertEqual(fit.call_args.args[2], expected_training)
        self.assertEqual(fit.call_args.args[0], self.raw)
        saved_state = json.loads((self.output / "preprocessing.json").read_text())
        self.assertEqual(saved_state, self.fitted_states[0])
        self.assertEqual(saved_state["training_unique_profiles"], len(expected_training))
        observed_source_indices = []
        for number, split in enumerate(("train", "dev", "test")):
            partition_order = order[number * 2:number * 2 + 2]
            expected = self.concatenated_audit.iloc[partition_order].reset_index(drop=True)
            actual = pd.read_parquet(self.output / f"{split}_audit.parquet")
            observed_source_indices.extend(actual.source_row_index.tolist())
            np.testing.assert_array_equal(actual.source_row_index, partition_order)
            np.testing.assert_array_equal(actual.source_array_index, partition_order % 2)
            np.testing.assert_array_equal(actual.source_split, expected.split)
            np.testing.assert_array_equal(actual.shuffled_row_index, np.arange(number * 2, number * 2 + 2))
            np.testing.assert_array_equal(actual.array_index, [0, 1])
            self.assertTrue(actual.split.eq(split).all())
            columns = [name for name in expected if name not in {"split", "array_index"}]
            pd.testing.assert_frame_equal(actual[columns], expected[columns])
            with np.load(self.output / f"{split}.npz", allow_pickle=False) as arrays:
                self.assertEqual(set(arrays.files), set(self.original_arrays["train"]))
                for name in arrays.files:
                    if name in {"home", "away"}:
                        rebuilt = np.asarray([
                            [self.vectors[(row.season, row.season_type, int(row[f"{name}_player_{slot}_id"]))]
                             for slot in range(1, 6)] for _, row in expected.iterrows()
                        ], np.float32)
                        np.testing.assert_array_equal(arrays[name], rebuilt)
                    else:
                        original = np.concatenate([self.original_arrays[source][name] for source in ("train", "dev", "test")])
                        np.testing.assert_array_equal(arrays[name], original[partition_order])
                        self.assertEqual(arrays[name].dtype, original.dtype)
        self.assertEqual(sorted(observed_source_indices), list(range(6)))
        summary = json.loads((self.output / "summary.json").read_text())
        manifest = json.loads((self.output / "feature_manifest.json").read_text())
        for document in (summary, manifest):
            self.assertEqual(document["split_policy"], "random_stint_once")
            self.assertTrue(document["shuffle_once"])
            self.assertEqual(document["split_seed"], 43)
            self.assertEqual(document["training_order"], "fixed")
            self.assertEqual(document["split_manifest_id"], expected_id)
        self.assertEqual({name: value["examples"] for name, value in summary["counts"].items()},
                         {"train": 2, "dev": 2, "test": 2})
        self.assertEqual(json.loads((self.output / "shuffle_report.json").read_text())["status"], "complete")
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_same_seed_repeats_order_and_output_array_values(self):
        self.build()
        repeated = self.output.with_name("repeated")
        self.build(output=repeated)
        np.testing.assert_array_equal(np.load(self.output / "shuffle_order.npy"), np.load(repeated / "shuffle_order.npy"))
        for split in ("train", "dev", "test"):
            with np.load(self.output / f"{split}.npz") as first, np.load(repeated / f"{split}.npz") as second:
                for name in first.files:
                    np.testing.assert_array_equal(first[name], second[name])
            pd.testing.assert_frame_equal(pd.read_parquet(self.output / f"{split}_audit.parquet"),
                                          pd.read_parquet(repeated / f"{split}_audit.parquet"))

    def test_existing_output_and_already_shuffled_inputs_are_preserved(self):
        self.build()
        before = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            self.build()
        destination = self.output.with_name("reshuffled")
        with self.assertRaisesRegex(ValueError, "already shuffled"):
            shuffle_once.run(self.output, self.raw, destination, seed=44)
        self.assertFalse(destination.exists())
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_bad_source_labels_fail_before_output_is_created(self):
        path = self.data / "train.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["margin"] = np.array([99., 0.], np.float32)
        np.savez_compressed(path, **arrays)
        with patch.object(shuffle_once, "profile_vectors") as fit:
            with self.assertRaisesRegex(ValueError, "margin differs from audit"):
                shuffle_once.run(self.data, self.raw, self.output, seed=43, chunk_rows=1)
            fit.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
