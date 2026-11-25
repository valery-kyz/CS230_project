"""Freeze four matched checkpoints before tests, with safe resume and flags."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiments.stints_outcome_labels.run as matrix
import experiments.stints_outcome_labels.report as report
import experiments.stints_outcome_labels.analyze_embeddings as embeddings


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.output = self.root / "outputs"
        self.chronological, self.shuffled = self.root / "chronological", self.root / "shuffled"
        parents = {name: {"examples": value} for name, value in (("train", 6), ("dev", 2), ("test", 2))}
        for directory, policy, sizes in (
            (self.chronological, "chronological", (4, 2, 1)),
            (self.shuffled, "random_stint_once_subset", (3, 2, 2)),
        ):
            directory.mkdir()
            summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
                           filter_applies_to=["train", "dev", "test"], source_stints=10,
                           retained_stints=7, excluded_stints=3, split_policy=policy,
                           counts={name: {"examples": value} for name, value in
                                   zip(("train", "dev", "test"), sizes)}, parent_counts=parents)
            (directory / "summary.json").write_text(json.dumps(summary))
            (directory / "feature_manifest.json").write_text(json.dumps(dict(feature_names=["x0", "x1", "x2"])))
        self.config = dict(epochs=3, seed=7, batch_size=2024, model_config=dict(feature_count=3))
        self.events = []
        self.fit_calls = []

    def fake_fit(self, directory, output, config):
        output = Path(output)
        self.fit_calls.append((Path(directory), output, dict(config)))
        self.events.append(("fit", output.parent.name, output.name))
        output.mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(config))
        (output / "metrics.json").write_text(json.dumps(dict(test_evaluated=False)))
        (output / "best.keras").write_bytes(b"frozen")

    def fake_evaluate(self, directory, split):
        self.assertEqual(split, "test")
        self.assertEqual(len(self.fit_calls), 4)
        self.assertTrue(all((output / "best.keras").is_file() for _, output, _ in self.fit_calls))
        directory = Path(directory)
        self.events.append(("test", directory.parent.name, directory.name))
        (directory / "metrics.json").write_text(json.dumps(dict(test_evaluated=True)))

    def fake_report(self, output):
        self.assertEqual(output, self.output)
        self.events.append(("report",))
        return dict(run_count=4)

    def fake_analysis(self, output):
        self.assertEqual(output, self.output)
        self.events.append(("analysis",))
        return dict(analyzed=4)

    def invoke(self, **kwargs):
        return matrix.run(self.output, self.chronological, self.shuffled, self.config, **kwargs)

    def patches(self):
        return (patch.object(matrix.train, "run", side_effect=self.fake_fit),
                patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate),
                patch.object(report, "run", side_effect=self.fake_report),
                patch.object(embeddings, "run", side_effect=self.fake_analysis))

    def test_four_fits_finish_before_any_test_or_embedding_analysis(self):
        fit, evaluate, summarize, analyze = self.patches()
        with fit, evaluate, summarize, analyze:
            result = self.invoke()
        self.assertEqual(result, dict(run_count=4, embedding_analysis=dict(analyzed=4)))
        self.assertEqual([event[0] for event in self.events], ["fit"] * 4 + ["test"] * 4 + ["report", "analysis"])
        self.assertEqual([(event[1], event[2]) for event in self.events[:4]],
                         [(policy, label) for policy in ("chronological", "shuffled") for label in matrix.train.LABELS])
        configurations = []
        for _, destination, config in self.fit_calls:
            self.assertEqual(config["label_kind"], destination.name)
            self.assertEqual(config["seed"], 7)
            self.assertEqual(config["batch_size"], 2024)
            configurations.append({key: value for key, value in config.items() if key != "label_kind"})
        self.assertTrue(all(value == configurations[0] for value in configurations))
        declaration = json.loads((self.output / "matrix.json").read_text())
        self.assertEqual(declaration["checkpoint_metric"], "val_outcome_bce")
        self.assertTrue(declaration["test_after_all_checkpoints_frozen"])
        self.assertEqual(declaration["cohort"]["retained_stints"], 7)

    def test_no_analysis_mode_keeps_four_training_and_final_tests(self):
        fit, evaluate, summarize, _ = self.patches()
        with fit, evaluate, summarize, patch.object(embeddings, "run", side_effect=AssertionError("Unexpected analysis")) as analyze:
            result = self.invoke(analyze=False)
        analyze.assert_not_called()
        self.assertEqual(result, dict(run_count=4))
        self.assertEqual([event[0] for event in self.events], ["fit"] * 4 + ["test"] * 4 + ["report"])

    def test_completed_identical_matrix_resumes_without_fit_or_test_and_preserves_bytes(self):
        fit, evaluate, summarize, _ = self.patches()
        with fit, evaluate, summarize:
            self.invoke(analyze=False)
        path = self.output / "matrix.json"
        saved = path.read_bytes()
        with patch.object(matrix.train, "run", side_effect=AssertionError("Unexpected retraining")) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=AssertionError("Unexpected repeated test")) as evaluate, \
             patch.object(report, "run", return_value={"resumed": True}), \
             patch.object(embeddings, "run", side_effect=AssertionError("Unexpected analysis")):
            result = self.invoke(analyze=False)
        self.assertEqual(result, {"resumed": True})
        fit.assert_not_called()
        evaluate.assert_not_called()
        self.assertEqual(path.read_bytes(), saved)

    def test_changed_matrix_configuration_is_rejected_without_training(self):
        fit, evaluate, summarize, _ = self.patches()
        with fit, evaluate, summarize:
            self.invoke(analyze=False)
        before = (self.output / "matrix.json").read_bytes()
        self.config["seed"] += 1
        with patch.object(matrix.train, "run") as fit, patch.object(matrix.train, "evaluate") as evaluate:
            with self.assertRaisesRegex(ValueError, "matrix configuration differs"):
                self.invoke(analyze=False)
        fit.assert_not_called()
        evaluate.assert_not_called()
        self.assertEqual(before, (self.output / "matrix.json").read_bytes())

    def test_changed_completed_run_configuration_is_rejected(self):
        fit, evaluate, summarize, _ = self.patches()
        with fit, evaluate, summarize:
            self.invoke(analyze=False)
        path = self.output / "chronological/soft/config.json"
        declaration = json.loads(path.read_text())
        declaration["seed"] += 1
        path.write_text(json.dumps(declaration))
        with patch.object(matrix.train, "run") as fit, patch.object(matrix.train, "evaluate") as evaluate:
            with self.assertRaisesRegex(ValueError, "Completed run configuration differs"):
                self.invoke(analyze=False)
        fit.assert_not_called()
        evaluate.assert_not_called()

    def test_cli_no_analysis_and_no_test_flags_are_forwarded(self):
        arguments = ["outcome-run", "--output-dir", str(self.output), "--epochs", "4", "--no-analysis", "--no-test"]
        with patch("sys.argv", arguments), patch.object(matrix, "run", return_value={}) as invoke:
            matrix.main()
        self.assertFalse(invoke.call_args.kwargs["analyze"])
        self.assertFalse(invoke.call_args.kwargs["evaluate_test"])
        self.assertEqual(invoke.call_args.args[3], dict(epochs=4))


if __name__ == "__main__":
    unittest.main()
