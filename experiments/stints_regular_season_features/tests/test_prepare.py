"""Regular-season profile remapping preserves every stint and source field."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

from experiments.stints_attention_regression.tests import test_rebuild_features as fixtures
from experiments.stints_regular_season_features import prepare
from experiments.stints_regular_season_features.feature_set import feature_set_id


class RegularProfilePreparationTests(unittest.TestCase):
    def setUp(self):
        fixtures.RebuildFeaturesTests.setUp(self)
        self.retained = [self.names[0], "has_season_profile"]
        plan = json.loads(self.plan.read_text())
        plan["missing_fraction_denominator"] = len(plan["source_feature_names"])
        self.plan.write_text(json.dumps(plan))
        patched = patch.object(prepare, "FEATURE_PLAN", self.plan)
        patched.start()
        self.addCleanup(patched.stop)
        self.feature_set = self.plan.with_name("tiny_feature_set.json")
        spec = dict(
            version=1, name="tiny_regular_profile_selection",
            original_feature_names=self.names, feature_names=self.retained,
            excluded_feature_names=[self.names[1]], original_feature_count=3,
            feature_count=2, excluded_feature_count=1,
            profile_source_policy="regular_season_only",
            missing_profile_policy="training_imputation_with_presence_flag",
        )
        spec["feature_set_id"] = feature_set_id(spec)
        self.feature_set.write_text(json.dumps(spec))
        self.spec = spec
        # Reproduce the already-frozen random-stint source assignments. The
        # builder must retain this order rather than sort by phase or player.
        order = np.random.default_rng(43).permutation(6).astype("<i8")
        np.save(self.data / "shuffle_order.npy", order)
        old_split_names = np.array(["train", "train", "dev", "dev", "test", "test"])
        for number, split in enumerate(("train", "dev", "test")):
            audit = self.audits[split].copy()
            audit["season_type"] = ["Regular Season", "Playoffs"]
            audit["game_id"] = [f"{split}_regular_game", f"{split}_playoff_game"]
            audit["source_row_index"] = order[number * 2:number * 2 + 2]
            audit["source_split"] = old_split_names[audit.source_row_index]
            audit["source_array_index"] = audit.source_row_index % 2
            audit["shuffled_row_index"] = np.arange(number * 2, number * 2 + 2)
            audit["unrelated_metadata"] = [number + 0.125, number + 0.75]
            if split == "train":
                # Player10 has a playoff record but no regular-season record.
                # Only the playoff stint includes them; the regular stint uses11.
                audit.loc[0, "away_player_5_id"] = 11
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            self.audits[split] = audit
        summary = json.loads((self.data / "summary.json").read_text())
        summary.update(split_policy="random_stint_once", shuffle_once=True, training_order="fixed",
                       split_seed=43, split_manifest_id=hashlib.sha256(order.tobytes()).hexdigest(),
                       training_unique_profiles=20)
        for count in summary["counts"].values():
            count["games"] = 2
        (self.data / "summary.json").write_text(json.dumps(summary))
        state = copy.deepcopy(self.old_state)
        state["training_unique_profiles"] = 20
        (self.data / "preprocessing.json").write_text(json.dumps(state))
        manifest = json.loads((self.data / "feature_manifest.json").read_text())
        manifest.update(cleaning_version="profiles_v2", split_policy=summary["split_policy"],
                        split_manifest_id=summary["split_manifest_id"])
        (self.data / "feature_manifest.json").write_text(json.dumps(manifest))
        raw_path = self.raw / "profiles/profiles.parquet"
        regular = pd.read_parquet(raw_path)
        playoffs = regular.copy()
        playoffs["season_type"] = "Playoffs"
        playoffs[self.names[0]] += 1000  # Clearly distinct, forbidden fallback values.
        regular = regular.loc[~(regular.season.eq("2020-21") & regular.player_id.eq(10))]
        regular = pd.concat([regular, pd.DataFrame([dict(
            season="2020-21", season_type="Regular Season", player_id=11,
            **{self.names[0]: -11., self.names[1]: 1.5},
        )])], ignore_index=True)
        raw = pd.concat([regular, playoffs], ignore_index=True)
        raw["player_name"] = raw.player_id.map(lambda player: f"Player{player}")
        raw.to_parquet(raw_path, index=False)
        self.missing_key = ("2020-21", "Regular Season", 10)
        self.mapped_vectors = {
            (row.season, "Regular Season", int(row.player_id)): np.array([row[self.names[0]], 1.], np.float32)
            for _, row in regular.iterrows()
        }
        self.mapped_vectors[self.missing_key] = np.array([0., 0.], np.float32)

    @staticmethod
    def expected_keys(audits):
        return {
            (row.season, "Regular Season", int(row[f"{side}_player_{slot}_id"]))
            for audit in audits for _, row in audit.iterrows()
            for side in ("home", "away") for slot in range(1, 6)
        }

    def build(self, *, bad_missing_flag=False):
        self.fitted_state = None

        def refit(raw, requests, training_keys, plan):
            self.fitted_state = dict(
                feature_names=self.retained, training_unique_profiles=len(training_keys),
                impute_values=[-5., 1.], centers=[-5., 0.], scales=[1., 1.],
                observed_counts=[len(training_keys) - 1, len(training_keys)],
                missing_counts=[1, 0], clipping_bounds={self.retained[0]: [-30., -1.]},
            )
            vectors = {key: self.mapped_vectors[key].copy() for key in requests}
            if bad_missing_flag:
                vectors[self.missing_key][1] = 1.
            return vectors, self.fitted_state

        with patch.object(prepare, "profile_vectors", side_effect=refit) as fit:
            report = prepare.run(self.data, self.raw, self.output, self.feature_set, chunk_rows=1)
        return report, fit

    def test_all_phases_use_regular_profiles_with_train_key_deduplication(self):
        before = {path: path.read_bytes() for root in (self.data, self.raw) for path in root.rglob("*") if path.is_file()}
        report, fit = self.build()
        requests = self.expected_keys(self.audits.values())
        training = self.expected_keys([self.audits["train"]])
        self.assertEqual(fit.call_args.args[1], requests)
        self.assertEqual(fit.call_args.args[2], training)
        self.assertEqual(len(training), 11)  # Same player across phases is fitted once.
        self.assertEqual({key[1] for key in requests}, {"Regular Season"})
        passed_plan = fit.call_args.args[3]
        self.assertEqual(passed_plan["feature_names"], self.retained)
        self.assertEqual(passed_plan["source_feature_names"], self.names[:2])
        self.assertEqual(passed_plan["missing_fraction_denominator"], 2)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["retained_stints"], 6)
        self.assertEqual(report["excluded_stints"], 0)
        self.assertTrue(report["playoff_stints_retained"])
        self.assertTrue(report["source_files_unchanged"])
        self.assertEqual(report["profile_source_policy"], "regular_season_only")
        self.assertEqual(report["feature_set_id"], self.spec["feature_set_id"])
        self.assertEqual(report["missing_fraction_denominator"], 2)
        for split, original in self.audits.items():
            actual = pd.read_parquet(self.output / f"{split}_audit.parquet")
            self.assertEqual(actual.season_type.tolist(), ["Regular Season", "Playoffs"])
            self.assertTrue(actual.profile_season_type.eq("Regular Season").all())
            pd.testing.assert_frame_equal(actual[original.columns], original)
            with np.load(self.output / f"{split}.npz", allow_pickle=False) as arrays:
                for side in ("home", "away"):
                    expected = [[self.mapped_vectors[(row.season, "Regular Season", int(row[f"{side}_player_{slot}_id"]))]
                                 for slot in range(1, 6)] for _, row in original.iterrows()]
                    np.testing.assert_array_equal(arrays[side], expected)
                    self.assertEqual(arrays[side].shape, (2, 5, 2))
            with zipfile.ZipFile(self.data / f"{split}.npz") as old, zipfile.ZipFile(self.output / f"{split}.npz") as new:
                self.assertEqual(old.namelist(), new.namelist())
                for name in old.namelist():
                    if name not in {"home.npy", "away.npy"}:
                        self.assertEqual(old.read(name), new.read(name), name)
        self.assertEqual((self.output / "shuffle_order.npy").read_bytes(), (self.data / "shuffle_order.npy").read_bytes())
        self.assertEqual(json.loads((self.output / "preprocessing.json").read_text()), self.fitted_state)
        manifest = json.loads((self.output / "feature_manifest.json").read_text())
        self.assertEqual(manifest["feature_names"], self.retained)
        self.assertEqual(manifest["original_feature_count"], 3)
        self.assertEqual(manifest["feature_count"], 2)
        self.assertEqual(manifest["excluded_feature_names"], [self.names[1]])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_missing_regular_profile_is_explicit_and_never_uses_playoff_values(self):
        report, _ = self.build()
        self.assertEqual(report["missing_regular_profile_keys"], [dict(
            season="2020-21", season_type="Regular Season", player_id=10,
            player_name="Player10", in_training=True,
        )])
        audit = pd.read_parquet(self.output / "train_audit.parquet")
        self.assertFalse(bool(audit.loc[1, "away_player_1_has_regular_season_profile"]))
        self.assertTrue(bool(audit.loc[0, "away_player_5_has_regular_season_profile"]))
        with np.load(self.output / "train.npz") as arrays:
            np.testing.assert_array_equal(arrays["away"][1, 0], [0., 0.])
            self.assertEqual(arrays["away"][0, 4, 1], 1.)
        self.assertEqual(report["splits"]["train"]["missing_regular_profile_appearances"], 1)

    def test_wrong_missing_profile_flag_fails_before_output_creation(self):
        with self.assertRaisesRegex(ValueError, "presence flags disagree"):
            self.build(bad_missing_flag=True)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            self.build()
        self.assertEqual(sentinel.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
