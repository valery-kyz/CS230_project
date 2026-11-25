"""The wrapper enforces its frozen profile policy before shared training starts."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from experiments.stints_regular_season_features.feature_set import DEFAULT_FEATURE_SET, load_feature_set
from experiments.stints_regular_season_features import train


class TrainingPolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        spec = load_feature_set()
        shutil.copy2(DEFAULT_FEATURE_SET, self.data / "feature_set.json")
        policy = {key: spec[key] for key in (
            "profile_source_policy", "missing_profile_policy", "feature_set_id", "original_feature_count",
            "feature_count", "excluded_feature_count", "excluded_feature_names")}
        policy["profile_season_type"] = "Regular Season"
        self.write("feature_manifest.json", dict(policy, feature_names=spec["feature_names"]))
        self.write("summary.json", dict(policy, stint_policy="all", excluded_stints=0,
                   source_stints=4, retained_stints=4,
                   counts={split: {"examples": 2} for split in ("train", "dev")}))
        self.write("preprocessing.json", dict(feature_names=spec["feature_names"]))
        self.write("build_report.json", dict(policy, status="complete", source_stints=4,
                   retained_stints=4, excluded_stints=0, playoff_stints_retained=True,
                   actual_game_phases_preserved=True))
        self.flags = [f"{side}_player_{slot}_has_regular_season_profile"
                      for side in ("home", "away") for slot in range(1, 6)]
        for split in ("train", "dev"):
            audit = pd.DataFrame({"profile_season_type": ["Regular Season"] * 2,
                                  **{column: [True, False] for column in self.flags}})
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)

    def write(self, filename, content):
        (self.data / filename).write_text(json.dumps(content))

    def test_defaults_delegate_452_context_fixed_order_and_read_no_test_or_targets(self):
        expected = {"test_evaluated": False}
        with patch("experiments.stints_attention_regression.train.run", return_value=expected) as shared, \
                patch.object(pd, "read_parquet", wraps=pd.read_parquet) as read:
            result = train.run(self.data, self.root / "fit")
        self.assertEqual(result, expected)
        directory, output, config = shared.call_args.args
        self.assertEqual((directory, output), (self.data, self.root / "fit"))
        self.assertEqual(config["model_config"]["feature_count"], 452)
        self.assertIs(config["model_config"]["use_context"], True)
        self.assertIs(config["shuffle_each_epoch"], False)
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["loss_config"]["short_stint_weight"], 1.0)
        self.assertEqual(config["loss_config"]["garbage_time_weight"], 1.0)
        self.assertEqual([call.args[0].name for call in read.call_args_list],
                         ["train_audit.parquet", "dev_audit.parquet"])
        for call in read.call_args_list:
            self.assertEqual(set(call.kwargs["columns"]), {"profile_season_type", *self.flags})
        self.assertIs(train.build_config(self.data, {"model_config": {"use_context": False}})
                      ["model_config"]["use_context"], False)

    def test_wrong_input_width_or_epoch_reshuffling_is_blocked_before_training(self):
        with patch("experiments.stints_attention_regression.train.run") as shared:
            for config, message in (({"model_config": {"feature_count": 507}}, "feature_count"),
                                    ({"shuffle_each_epoch": True}, "shuffle_each_epoch")):
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, message):
                    train.run(self.data, self.root / "fit", config)
            shared.assert_not_called()

    def test_incomplete_build_wrong_profile_phase_or_nonboolean_flags_are_blocked(self):
        report_path = self.data / "build_report.json"
        original = json.loads(report_path.read_text())
        self.write("build_report.json", dict(original, status="writing"))
        with self.assertRaisesRegex(ValueError, "complete.*build_report"):
            train.validate_dataset(self.data)
        self.write("build_report.json", original)
        audit_path = self.data / "train_audit.parquet"
        audit = pd.read_parquet(audit_path)
        audit.loc[0, "profile_season_type"] = "Playoffs"
        audit.to_parquet(audit_path, index=False)
        with self.assertRaisesRegex(ValueError, "profile_season_type"):
            train.validate_dataset(self.data)
        audit["profile_season_type"] = "Regular Season"
        audit[self.flags[0]] = [1, 0]
        audit.to_parquet(audit_path, index=False)
        with self.assertRaisesRegex(ValueError, "complete booleans"):
            train.validate_dataset(self.data)

    def make_min120_policy(self):
        counts = {split: {"examples": count} for split, count in (("train", 2), ("dev", 2), ("test", 1))}
        policy = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=120.0,
                      filter_applies_to=["train", "dev", "test"], source_stints=8,
                      retained_stints=5, excluded_stints=3, counts=counts,
                      split_policy="random_stint_once_subset", split_seed=43, shuffle_once=True,
                      training_order="fixed", split_manifest_id="b" * 64,
                      parent_split_manifest_id="a" * 64,
                      parent_counts={split: {"examples": count}
                                     for split, count in (("train", 3), ("dev", 3), ("test", 2))})
        for filename in ("feature_manifest.json", "summary.json", "build_report.json"):
            artifact = json.loads((self.data / filename).read_text())
            artifact.update(policy)
            if filename == "build_report.json":
                artifact.update(rows_filtered_by_duration_only=True,
                                parent_split_membership_and_relative_order_preserved=True)
            self.write(filename, artifact)

    def test_completed_inclusive_min120_cohort_is_accepted_with_fixed_training_order(self):
        self.make_min120_policy()
        with patch("experiments.stints_attention_regression.train.run", return_value={"test_evaluated": False}) as shared:
            train.run(self.data, self.root / "run_min120")
        config = shared.call_args.args[2]
        self.assertEqual(config["model_config"]["feature_count"], 452)
        self.assertIs(config["model_config"]["use_context"], True)
        self.assertIs(config["shuffle_each_epoch"], False)
        self.assertEqual(train.DEFAULT_DATA_DIR.name, "stints_6seasons_regular_profiles_452_min120")

    def test_min120_build_report_must_match_inclusive_cutoff_all_splits_and_counts(self):
        self.make_min120_policy()
        path = self.data / "build_report.json"
        original = json.loads(path.read_text())
        cases = (("min_stint_seconds_inclusive", 119.0, "inclusive duration cutoff"),
                 ("filter_applies_to", ["train"], "inclusive duration cutoff"),
                 ("rows_filtered_by_duration_only", False, "inclusive duration cutoff"),
                 ("retained_stints", 4, "cohort counts"))
        for key, value, message in cases:
            with self.subTest(field=key):
                self.write("build_report.json", dict(original, **{key: value}))
                with self.assertRaisesRegex(ValueError, message):
                    train.validate_dataset(self.data)
        self.write("build_report.json", original)
        summary = json.loads((self.data / "summary.json").read_text())
        summary["excluded_stints"] = 2
        self.write("summary.json", summary)
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            train.validate_dataset(self.data)


if __name__ == "__main__":
    unittest.main()
