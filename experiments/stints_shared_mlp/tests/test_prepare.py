"""Duration filtering must preserve rows and refit only retained training data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_shared_mlp import prepare
from experiments.stints_shared_mlp.data import (
    build_vocabulary, check_audit_split_separation, check_split_separation, load_split,
)
from project.data_pipeline.prepare import profile_vectors


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.data, self.raw, self.output = root / "parent", root / "raw", root / "filtered"
        self.data.mkdir()
        (self.raw / "profiles").mkdir(parents=True)
        self.names = ["toy_stat", "has_season_profile", "season_stats_missing_fraction"]
        self.plan = root / "feature_plan.json"
        self.plan.write_text(json.dumps(dict(feature_names=self.names, source_feature_names=["toy_stat"],
                                              missing_fraction_denominator=1)))
        self.patch_plan = patch.object(prepare, "FEATURE_PLAN", self.plan)
        self.patch_plan.start()
        self.addCleanup(self.patch_plan.stop)
        durations = dict(train=[59.9, 60., 61., 120.], dev=[60., 59., 90., 10.], test=[30., 60., 120., 20.])
        self.indices = dict(train=np.array([1, 2, 3]), dev=np.array([0, 2]), test=np.array([1, 2]))
        self.originals, self.original_arrays, profiles = {}, {}, []
        for block, split in enumerate(prepare.SPLITS):
            season = f"202{block}-2{block + 1}"
            audit = pd.DataFrame(dict(
                game_id=[f"{split}_game"] * 4, stint_id=[f"stint{index}" for index in range(4)],
                game_date=[f"202{block + 1}-01-01"] * 4, split=[split] * 4,
                season=[season] * 4, season_type=["Regular Season", "Regular Season", "Playoffs", "Regular Season"],
                array_index=np.arange(4), home_points=[0, 2, 3, 4], away_points=[1, 0, 3, 2],
                duration_seconds=durations[split], start_period=[1] * 4, start_seconds_remaining=[600.] * 4,
                start_home_points=[0] * 4, start_away_points=[0] * 4, starters_on_court=[10.] * 4))
            for slot, column in enumerate(prepare.rebuild.PLAYER_COLUMNS):
                audit[column] = block * 100 + np.arange(4) * 10 + slot + 1
            for index, row in audit.iterrows():
                for column in prepare.rebuild.PLAYER_COLUMNS:
                    player = int(row[column])
                    value = float(player) if split == "train" and index > 0 else 1000000. + player
                    profiles.append(dict(season=season, season_type=row.season_type, player_id=player, toy_stat=value))
            arrays = dict(home=np.full((4, 5, 3), 99., np.float32),
                          away=np.full((4, 5, 3), 98., np.float32),
                          margin=(audit.home_points - audit.away_points).to_numpy(np.float32),
                          duration_seconds=np.asarray(durations[split], np.float32),
                          context=np.arange(8, dtype=np.float32).reshape(4, 2) + block,
                          target=np.array([0, 1, .5, 1], np.float32),
                          row_marker=block * 4 + np.arange(4, dtype=np.int32))
            self.originals[split], self.original_arrays[split] = audit, arrays
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            np.savez_compressed(self.data / f"{split}.npz", **arrays)
        pd.DataFrame(profiles).to_parquet(self.raw / "profiles/profiles.parquet", index=False)
        (self.raw / "profiles/feature_manifest.json").write_text(json.dumps(dict(
            feature_timing="same_season_final", features=dict(toy_stat=dict(kind="count", unit="per_game")))))
        self.summary = dict(stint_policy="all", source_stints=12, retained_stints=12, excluded_stints=0,
                            counts={split: dict(examples=4, games=1) for split in prepare.SPLITS})
        (self.data / "summary.json").write_text(json.dumps(self.summary))
        (self.data / "feature_manifest.json").write_text(json.dumps(dict(
            feature_names=self.names, feature_timing="same_season_final", cleaning_version="profiles_v2")))
        (self.data / "preprocessing.json").write_text(json.dumps(dict(feature_names=self.names,
            training_unique_profiles=40, centers=[10000., 0., 0.])))

    def build(self):
        with patch.object(prepare, "profile_vectors", wraps=profile_vectors) as fit:
            report = prepare.run(self.data, self.output, raw_dir=self.raw, chunk_rows=1)
        return report, fit

    def assert_output_rows(self, report):
        for split, indices in self.indices.items():
            expected = self.originals[split].iloc[indices].reset_index(drop=True)
            actual = pd.read_parquet(self.output / f"{split}_audit.parquet")
            pd.testing.assert_frame_equal(actual.drop(columns=["array_index", "parent_array_index"]),
                                          expected.drop(columns="array_index"))
            np.testing.assert_array_equal(actual.parent_array_index, indices)
            np.testing.assert_array_equal(actual.array_index, np.arange(len(indices)))
            self.assertTrue(actual.duration_seconds.ge(60).all())
            with np.load(self.output / f"{split}.npz", allow_pickle=False) as arrays:
                self.assertEqual(arrays.files, list(self.original_arrays[split]))
                for key, source in self.original_arrays[split].items():
                    if key not in {"home", "away"}:
                        np.testing.assert_array_equal(arrays[key], source[indices])
                        self.assertEqual(arrays[key].dtype, source.dtype)
            self.assertEqual(report["splits"][split]["rows"], len(indices))

    def test_inclusive_cutoff_and_invalid_durations(self):
        audit = pd.DataFrame(dict(duration_seconds=[59.999, 60., 60.001, 120.]))
        np.testing.assert_array_equal(prepare.retained_rows(audit), [1, 2, 3])
        for invalid in (0., -1., np.nan, np.inf):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite and positive"):
                prepare.retained_rows(pd.DataFrame(dict(duration_seconds=[60., invalid])))
        for cutoff in (0., -1., np.nan, np.inf, True):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "min_stint_seconds"):
                prepare.retained_rows(audit, cutoff)

    def test_all_splits_keep_parent_order_and_scaling_uses_only_retained_training_profiles(self):
        before = {path: path.read_bytes() for root in (self.data, self.raw)
                  for path in root.rglob("*") if path.is_file()}
        report, fit = self.build()
        expected_training = prepare.profile_keys(self.originals["train"].iloc[self.indices["train"]])
        expected_requests = set.union(*(prepare.profile_keys(audit.iloc[self.indices[split]])
                                        for split, audit in self.originals.items()))
        self.assertEqual(fit.call_args.args[1], expected_requests)
        self.assertEqual(fit.call_args.args[2], expected_training)
        self.assertEqual(len(expected_training), 30)
        self.assertTrue(any(key[1] == "Playoffs" for key in expected_training))
        state = json.loads((self.output / "preprocessing.json").read_text())
        self.assertEqual(state["feature_names"], self.names)
        self.assertEqual(state["training_unique_profiles"], 30)
        # IDs11..40 are the only retained training observations. Removed train
        # and all dev/test profiles have extreme values and must not affect fit.
        self.assertAlmostEqual(state["centers"][0], 25.5, places=6)
        self.assertEqual(report["retained_stints"], 7)
        self.assertEqual(report["excluded_stints"], 5)
        self.assertEqual(report["source_stints"], 12)
        self.assertEqual(report["split_policy"], "chronological")
        self.assertEqual(report["filter_applies_to"], ["train", "dev", "test"])
        self.assertEqual(report["min_stint_seconds_inclusive"], 60.)
        self.assertTrue(report["preprocessing_refit_on_unique_retained_training_profiles"])
        self.assertTrue(report["parent_split_membership_and_relative_order_preserved"])
        self.assert_output_rows(report)
        for path, value in before.items():
            self.assertEqual(path.read_bytes(), value)
        vocabulary = build_vocabulary(self.output)
        splits = [load_split(self.output, split, vocabulary, feature_count=3) for split in prepare.SPLITS]
        check_split_separation(*splits)
        self.assertEqual([len(split) for split in splits], [3, 2, 2])
        self.assertTrue(all(np.all(split.features["minutes"] >= 1.) for split in splits))

    def make_random_parent(self):
        order = np.array([2, 0, 5, 9, 1, 8, 4, 11, 3, 6, 10, 7], dtype="<i8")
        audits = []
        for block, split in enumerate(prepare.SPLITS):
            audit = self.originals[split].copy()
            audit["source_split"] = split
            audit["source_array_index"] = np.arange(4)
            audit["source_row_index"] = block * 4 + np.arange(4)
            audits.append(audit)
        full = pd.concat(audits, ignore_index=True)
        arrays = {name: np.concatenate([self.original_arrays[split][name] for split in prepare.SPLITS])
                  for name in self.original_arrays["train"]}
        self.summary.update(split_policy="random_stint_once", split_seed=43, shuffle_once=True,
                            training_order="fixed", split_manifest_id=hashlib.sha256(order.tobytes()).hexdigest())
        (self.data / "summary.json").write_text(json.dumps(self.summary))
        np.save(self.data / "shuffle_order.npy", order, allow_pickle=False)
        for block, split in enumerate(prepare.SPLITS):
            selected = order[block * 4:(block + 1) * 4]
            audit = full.iloc[selected].copy().reset_index(drop=True)
            audit["split"] = split
            audit["array_index"] = np.arange(4)
            audit["shuffled_row_index"] = block * 4 + np.arange(4)
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            self.originals[split] = audit
            self.original_arrays[split] = {name: value[selected] for name, value in arrays.items()}
            np.savez_compressed(self.data / f"{split}.npz", **self.original_arrays[split])
            self.indices[split] = np.flatnonzero(audit.duration_seconds.to_numpy() >= 60)
        return order

    def test_random_subset_preserves_parent_provenance_and_validates_full_retained_hash(self):
        parent_order = self.make_random_parent()
        report, fit = self.build()
        self.assert_output_rows(report)
        summary = json.loads((self.output / "summary.json").read_text())
        permutation = np.concatenate([self.originals[split].source_row_index.iloc[self.indices[split]].to_numpy()
                                      for split in prepare.SPLITS]).astype("<i8")
        self.assertEqual(summary["split_policy"], "random_stint_once_subset")
        self.assertEqual(summary["parent_counts"], self.summary["counts"])
        self.assertEqual(summary["parent_split_manifest_id"], self.summary["split_manifest_id"])
        self.assertEqual(summary["split_manifest_id"], hashlib.sha256(permutation.tobytes()).hexdigest())
        np.testing.assert_array_equal(np.load(self.output / "shuffle_order.npy"), permutation)
        np.testing.assert_array_equal(np.load(self.output / "parent_shuffle_order.npy"), parent_order)
        self.assertEqual(fit.call_args.args[2], prepare.profile_keys(
            self.originals["train"].iloc[self.indices["train"]]))
        check_audit_split_separation(self.output)
        vocabulary = build_vocabulary(self.output)
        splits = [load_split(self.output, split, vocabulary, feature_count=3) for split in prepare.SPLITS]
        check_split_separation(*splits)
        self.assertEqual([len(split) for split in splits], [2, 2, 3])

    def test_existing_outputs_and_empty_partitions_are_rejected_without_mutation(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            self.build()
        self.assertEqual(sentinel.read_text(), "preserve")
        empty_output = self.output.with_name("empty")
        with self.assertRaisesRegex(ValueError, "Every filtered split"):
            prepare.run(self.data, empty_output, min_stint_seconds=121, raw_dir=self.raw)
        self.assertFalse(empty_output.exists())


if __name__ == "__main__":
    unittest.main()
