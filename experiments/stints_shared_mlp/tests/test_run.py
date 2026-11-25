"""Matrix orchestration must freeze every checkpoint before final test reads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiments.stints_shared_mlp.run as matrix
import experiments.stints_shared_mlp.report as report


class MatrixRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.chronological = self.root / "chronological_data"
        self.shuffled = self.root / "shuffled_data"
        self.output = self.root / "outputs"
        counts = {name: {"examples": count} for name, count in (("train", 5), ("dev", 3), ("test", 2))}
        for directory, policy in ((self.chronological, "chronological"),
                                  (self.shuffled, "random_stint_once")):
            directory.mkdir()
            (directory / "summary.json").write_text(json.dumps(dict(
                stint_policy="all", split_policy=policy, counts=counts,
                source_stints=10, retained_stints=10, excluded_stints=0)))
            (directory / "feature_manifest.json").write_text(json.dumps(dict(
                feature_names=["x0", "x1", "x2"])))
        self.config = dict(seed=7, epochs=3, batch_size=2024, model_config=dict(feature_count=3))
        self.events = []
        self.train_calls = []

    def fake_train(self, directory, destination, config):
        destination = Path(destination)
        self.events.append(("train", destination.parent.name, destination.name))
        self.train_calls.append((Path(directory), destination, config))
        destination.mkdir(parents=True)
        (destination / "config.json").write_text(json.dumps(config))
        (destination / "metrics.json").write_text(json.dumps(dict(test_evaluated=False)))
        # Stand-ins prove every selected checkpoint exists before any test call.
        (destination / "best.keras").write_bytes(b"frozen checkpoint")

    def fake_evaluate(self, destination, split):
        self.assertEqual(split, "test")
        self.assertEqual(len(self.train_calls), 6)
        for _, checkpoint_directory, _ in self.train_calls:
            self.assertTrue((checkpoint_directory / "best.keras").is_file())
        destination = Path(destination)
        self.events.append(("test", destination.parent.name, destination.name))
        (destination / "metrics.json").write_text(json.dumps(dict(test_evaluated=True)))
        return {"evaluated": split}

    def fake_report(self, output):
        self.assertEqual(Path(output), self.output)
        self.events.append(("report",))
        return {"runs": 6}

    def invoke(self, **kwargs):
        return matrix.run(self.output, self.chronological, self.shuffled, self.config, **kwargs)

    def filter_summaries(self, chronological=(4, 2, 1), shuffled=(3, 3, 1), cutoff=60.):
        """Keep parent memberships, so filtered partition sizes can differ."""
        for directory, retained in ((self.chronological, chronological), (self.shuffled, shuffled)):
            path = directory / "summary.json"
            summary = json.loads(path.read_text())
            summary.update(
                stint_policy="duration_gte", min_stint_seconds_inclusive=cutoff,
                filter_applies_to=["train", "dev", "test"],
                parent_counts=summary["counts"], retained_stints=sum(retained),
                excluded_stints=summary["source_stints"] - sum(retained),
                counts={name: {"examples": count}
                        for name, count in zip(("train", "dev", "test"), retained)},
            )
            if directory == self.shuffled:
                summary.update(split_policy="random_stint_once_subset", shuffle_once=True,
                               training_order="fixed", split_seed=43,
                               parent_split_manifest_id="0" * 64, split_manifest_id="1" * 64)
            path.write_text(json.dumps(summary))

    def assert_rejected_before_training(self, message):
        with patch.object(matrix.train, "run") as fit, \
             patch.object(matrix.train, "evaluate") as evaluate, \
             patch.object(report, "run") as summarize:
            with self.assertRaisesRegex(ValueError, message):
                self.invoke()
        fit.assert_not_called()
        evaluate.assert_not_called()
        summarize.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_all_six_matched_runs_finish_before_any_final_test_evaluation(self):
        with patch.object(matrix.train, "run", side_effect=self.fake_train) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate) as evaluate, \
             patch.object(report, "run", side_effect=self.fake_report):
            result = self.invoke()
        self.assertEqual(result, {"runs": 6})
        self.assertEqual(fit.call_count, 6)
        self.assertEqual(evaluate.call_count, 6)
        self.assertEqual([event[0] for event in self.events], ["train"] * 6 + ["test"] * 6 + ["report"])
        expected_order = [(policy, loss) for policy in ("chronological", "shuffled") for loss in matrix.train.LOSSES]
        self.assertEqual([(event[1], event[2]) for event in self.events[:6]], expected_order)
        base_config = None
        for _, destination, config in self.train_calls:
            self.assertEqual(config["loss_name"], destination.name)
            self.assertEqual(config["seed"], 7)
            self.assertEqual(config["batch_size"], 2024)
            self.assertFalse(config["shuffle_each_epoch"])
            matched = {key: value for key, value in config.items() if key != "loss_name"}
            if base_config is None:
                base_config = matched
            self.assertEqual(matched, base_config)

    def test_completed_identical_matrix_resumes_without_retraining_or_retesting(self):
        with patch.object(matrix.train, "run", side_effect=self.fake_train), \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate), \
             patch.object(report, "run", side_effect=self.fake_report):
            self.invoke()
        previous_matrix = (self.output / "matrix.json").read_bytes()
        with patch.object(matrix.train, "run", side_effect=AssertionError("Retraining completed run")) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=AssertionError("Repeating frozen test")) as evaluate, \
             patch.object(report, "run", return_value={"resumed": True}) as summarize:
            result = self.invoke()
        self.assertEqual(result, {"resumed": True})
        fit.assert_not_called()
        evaluate.assert_not_called()
        summarize.assert_called_once_with(self.output)
        self.assertEqual((self.output / "matrix.json").read_bytes(), previous_matrix)

    def test_mismatched_partition_sizes_fail_before_any_training(self):
        path = self.shuffled / "summary.json"
        summary = json.loads(path.read_text())
        summary["counts"]["dev"]["examples"] += 1
        path.write_text(json.dumps(summary))
        with patch.object(matrix.train, "run") as fit, \
             patch.object(matrix.train, "evaluate") as evaluate, \
             patch.object(report, "run") as summarize:
            with self.assertRaisesRegex(ValueError, "same partition sizes"):
                self.invoke()
        fit.assert_not_called()
        evaluate.assert_not_called()
        summarize.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_legacy_matrix_resumes_without_rewriting_original_bytes(self):
        with patch.object(matrix.train, "run", side_effect=self.fake_train), \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate), \
             patch.object(report, "run", side_effect=self.fake_report):
            self.invoke()
        path = self.output / "matrix.json"
        previous = json.loads(path.read_text())
        previous.pop("cohort")
        # Deliberately use different formatting to detect any attempted rewrite.
        path.write_text(json.dumps(previous, separators=(",", ":")) + "\n")
        original_bytes = path.read_bytes()
        with patch.object(matrix.train, "run", side_effect=AssertionError("Retraining legacy run")) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=AssertionError("Repeating legacy test")) as evaluate, \
             patch.object(report, "run", return_value={"legacy_resumed": True}):
            result = self.invoke()
        self.assertEqual(result, {"legacy_resumed": True})
        fit.assert_not_called()
        evaluate.assert_not_called()
        self.assertEqual(path.read_bytes(), original_bytes)

    def test_legacy_matrix_still_requires_exact_match_of_every_other_field(self):
        with patch.object(matrix.train, "run", side_effect=self.fake_train), \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate), \
             patch.object(report, "run", side_effect=self.fake_report):
            self.invoke()
        path = self.output / "matrix.json"
        previous = json.loads(path.read_text())
        previous.pop("cohort")
        previous["config"]["seed"] += 1
        path.write_text(json.dumps(previous))
        original_bytes = path.read_bytes()
        with patch.object(matrix.train, "run") as fit, \
             patch.object(matrix.train, "evaluate") as evaluate, \
             patch.object(report, "run") as summarize:
            with self.assertRaisesRegex(ValueError, "Existing run matrix differs"):
                self.invoke()
        fit.assert_not_called()
        evaluate.assert_not_called()
        summarize.assert_not_called()
        self.assertEqual(path.read_bytes(), original_bytes)

    def test_explicit_no_test_mode_only_trains_and_reports(self):
        with patch.object(matrix.train, "run", side_effect=self.fake_train) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=AssertionError("Test disabled")) as evaluate, \
             patch.object(report, "run", side_effect=self.fake_report):
            self.invoke(evaluate_test=False)
        self.assertEqual(fit.call_count, 6)
        evaluate.assert_not_called()
        self.assertEqual([event[0] for event in self.events], ["train"] * 6 + ["report"])
        self.assertFalse(json.loads((self.output / "matrix.json").read_text())["evaluate_test"])

    def test_filtered_cohort_accepts_different_retained_partition_sizes(self):
        self.filter_summaries()
        with patch.object(matrix.train, "run", side_effect=self.fake_train) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate) as evaluate, \
             patch.object(report, "run", side_effect=self.fake_report):
            self.invoke()
        self.assertEqual(fit.call_count, 6)
        self.assertEqual(evaluate.call_count, 6)
        cohort = json.loads((self.output / "matrix.json").read_text())["cohort"]
        self.assertEqual(cohort["stint_policy"], "duration_gte")
        self.assertEqual(cohort["min_stint_seconds_inclusive"], 60.)
        self.assertEqual(cohort["filter_applies_to"], ["train", "dev", "test"])
        self.assertEqual(cohort["source_stints"], 10)
        self.assertEqual(cohort["retained_stints"], 7)
        self.assertEqual(cohort["counts"]["chronological"], dict(train=4, dev=2, test=1))
        self.assertEqual(cohort["counts"]["shuffled"], dict(train=3, dev=3, test=1))
        self.assertEqual(cohort["parent_counts"]["chronological"], dict(train=5, dev=3, test=2))
        self.assertTrue(all(config["batch_size"] == 2024 for _, _, config in self.train_calls))

    def test_different_duration_cutoffs_fail_before_training(self):
        self.filter_summaries()
        path = self.shuffled / "summary.json"
        summary = json.loads(path.read_text())
        summary["min_stint_seconds_inclusive"] = 120.
        path.write_text(json.dumps(summary))
        self.assert_rejected_before_training("same inclusive duration cutoff")

    def test_mixed_all_and_filtered_cohorts_fail_before_training(self):
        original_shuffled = (self.shuffled / "summary.json").read_text()
        self.filter_summaries()
        (self.shuffled / "summary.json").write_text(original_shuffled)
        self.assert_rejected_before_training("same stint policy")

    def test_different_retained_cohort_totals_fail_before_training(self):
        self.filter_summaries(shuffled=(3, 2, 1))
        self.assert_rejected_before_training("same retained stint cohort size")

    def test_duration_filter_must_apply_to_every_partition(self):
        self.filter_summaries()
        path = self.chronological / "summary.json"
        summary = json.loads(path.read_text())
        summary["filter_applies_to"] = ["train", "dev"]
        path.write_text(json.dumps(summary))
        self.assert_rejected_before_training("all three splits")

    def test_shuffled_filtered_cohort_requires_explicit_subset_policy(self):
        self.filter_summaries()
        path = self.shuffled / "summary.json"
        summary = json.loads(path.read_text())
        summary["split_policy"] = "random_stint_once"
        path.write_text(json.dumps(summary))
        self.assert_rejected_before_training("random_stint_once_subset")

    def test_unknown_split_policy_fails_before_training(self):
        path = self.chronological / "summary.json"
        summary = json.loads(path.read_text())
        summary["split_policy"] = "unknown"
        path.write_text(json.dumps(summary))
        self.assert_rejected_before_training("prepared split policy must be chronological")

    def test_different_parent_partition_sizes_fail_before_training(self):
        self.filter_summaries()
        path = self.chronological / "summary.json"
        summary = json.loads(path.read_text())
        summary["parent_counts"] = {name: {"examples": count} for name, count in
                                     (("train", 6), ("dev", 2), ("test", 2))}
        path.write_text(json.dumps(summary))
        self.assert_rejected_before_training("same original parent partition sizes")


if __name__ == "__main__":
    unittest.main()
