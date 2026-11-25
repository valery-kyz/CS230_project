"""Completed-run report checks using synthetic metrics, without model imports."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_attention_regression import followup_report


def write_fixture(root):
    root = Path(root)

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def metric(mse, count):
        return dict(examples=count, mse=mse, rmse=math.sqrt(mse), mae=2., weighted_mse=mse)

    def neural(name, train_mse, dev_mse, context=False):
        directory = root / name
        result = dict(best_epoch=2, checkpoint_metric="val_mse", test_evaluated=False,
                      train=dict(model=metric(train_mse, 10), constant_baseline=metric(12., 10)),
                      dev=dict(model=metric(dev_mse, 4), constant_baseline=metric(10., 4)))
        save(directory / "metrics.json", result)
        save(directory / "config.json", dict(seed=42, model_config={"use_context": context}))
        save(directory / "feature_manifest.json", {"cleaning_version": "profiles_v2"})
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "mse", "val_mse"])
            writer.writeheader()
            writer.writerows([dict(epoch=0, mse=train_mse + .4, val_mse=dev_mse + .3),
                              dict(epoch=1, mse=train_mse, val_mse=dev_mse)])
        return directory

    neural("attention_players_only", 10.5, 9.4)
    neural("attention_with_context", 10.2, 9.1, True)
    original = neural("original_reference", 10.6, 9.5)
    selected = {}
    for name, dev_mse in (("players_only", 9.3), ("with_context", 9.2)):
        selected[name] = dict(penalty=.1, train=metric(10.4, 10) | {"constant_mse": 12.},
                              dev=metric(dev_mse, 4) | {"constant_mse": 10.})
    save(root / "linear/metrics.json", dict(test_evaluated=False, selected=selected))
    save(root / "memorization/metrics.json", dict(status="passed", passed=True, examples=32,
         dev_or_test_read=False, best_mse=.0015, initial_mse=16., best_step=60,
         criteria={"mse_at_most": .01}, steps_completed=60))
    with (root / "memorization/history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "mse"])
        writer.writeheader()
        writer.writerows([dict(step=0, mse=16.), dict(step=20, mse=2.),
                          dict(step=40, mse=.2), dict(step=60, mse=.0015)])
    for name in ("state_reconstruction.json", "normalization_math.json", "tensor_reconstruction.json"):
        save(root / "feature_audit" / name, {"status": "passed"})
    return original


class FollowupReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original = write_fixture(self.root)

    def test_report_writes_comparison_and_three_readable_plots(self):
        original_bytes = (self.original / "metrics.json").read_bytes()
        result = followup_report.report(self.root, self.original)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["cleaning_policy"], "profiles_v2")
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(len(result["comparison"]), 6)
        self.assertEqual(result["best_corrected_model"]["model"], "Attention: starting context")
        self.assertAlmostEqual(result["best_corrected_model"]["dev_mse_reduction_percent"], 9.)
        self.assertEqual((self.original / "metrics.json").read_bytes(), original_bytes)
        for name in ("comparison.png", "learning_curves.png", "memorization_curve.png"):
            self.assertGreater((self.root / name).stat().st_size, 10_000)
        with (self.root / "comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["dev_mse"], "10.0")

    def test_incomplete_context_run_fails_before_writing_a_summary(self):
        (self.root / "attention_with_context/metrics.json").unlink()
        with self.assertRaisesRegex(ValueError, "Completed result is missing"):
            followup_report.report(self.root, self.original)
        self.assertFalse((self.root / "summary.json").exists())

    def test_inconsistent_counts_or_baseline_are_rejected(self):
        path = self.root / "linear/metrics.json"
        initial = json.loads(path.read_text())
        for field, value in (("examples", 7), ("constant_mse", 99.)):
            with self.subTest(field=field):
                changed = json.loads(json.dumps(initial))
                changed["selected"]["players_only"]["dev"][field] = value
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "counts or constant-baseline"):
                    followup_report.report(self.root, self.original)
        self.assertFalse((self.root / "summary.json").exists())

    def test_old_reference_can_be_explicitly_omitted(self):
        with patch.object(followup_report, "_plots"):
            result = followup_report.report(self.root, original_reference=False)
        self.assertEqual(len(result["comparison"]), 5)
        self.assertIsNone(result["original_reference"])

    def test_neural_comparison_rejects_unmatched_training_settings(self):
        path = self.root / "attention_with_context/config.json"
        config = json.loads(path.read_text())
        config["learning_rate"] = 0.1
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "comparison configurations"):
            followup_report.report(self.root, self.original)
        self.assertFalse((self.root / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
