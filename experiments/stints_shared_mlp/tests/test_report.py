"""The comparison must select on dev, preserve baselines, and expose bias."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_shared_mlp.metrics import duration_metrics, point_metrics
from experiments.stints_shared_mlp.report import run


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.target = np.array([[0., 0.], [2., 0.], [0., 3.], [9., 7.]], np.float32)
        self.minutes = np.array([[.1], [.4], [1.2], [4.]], np.float32)

    def tearDown(self):
        self.temporary.cleanup()

    def make_run(self, policy, loss, dev_offset, test_offset=None):
        directory = self.root / policy / loss
        directory.mkdir(parents=True)
        split_policy = "chronological" if policy == "chronological" else "random_stint_once"
        config = dict(loss_name=loss, split_policy=split_policy, seed=42,
                      initial_weight_sha256="same_weights", baseline_rates_per_minute=[2., 2.],
                      loss_config=dict(duration_floor_minutes=.25))
        (directory / "config.json").write_text(json.dumps(config))
        metrics = dict(loss_name=loss, split_policy=split_policy, best_epoch=2)
        baseline = self.minutes * np.array([[2., 2.]], np.float32)
        for partition, offset in (("train", .2), ("dev", dev_offset), ("test", test_offset)):
            if offset is None:
                continue
            prediction = self.target + np.array([[offset, 0.]], np.float32)
            metrics[partition] = dict(
                metrics=point_metrics(self.target, prediction),
                duration_buckets=duration_metrics(self.target, prediction, self.minutes),
                constant_rate_baseline=point_metrics(self.target, baseline),
                constant_rate_baseline_duration_buckets=duration_metrics(self.target, baseline, self.minutes))
        (directory / "metrics.json").write_text(json.dumps(metrics))
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "joint_mse", "val_joint_mse", "val_home_mse", "val_away_mse", "val_diff_mse"])
            writer.writeheader()
            for epoch in range(2):
                writer.writerow(dict(epoch=epoch, joint_mse=2. / (epoch + 1), val_joint_mse=3. / (epoch + 1),
                                     val_home_mse=3., val_away_mse=2., val_diff_mse=4.))
        return directory

    def test_six_run_report_selects_on_dev_and_exports_metrics_and_plots(self):
        for policy in ("chronological", "shuffled"):
            self.make_run(policy, "duration_huber", .2, test_offset=5.)
            self.make_run(policy, "poisson", .4, test_offset=.1)
            self.make_run(policy, "negative_binomial", .6, test_offset=.2)
        result = run(self.root)
        self.assertEqual(result["run_count"], 6)
        self.assertEqual(result["test_evaluated_runs"], 6)
        self.assertEqual({row["loss_name"] for row in result["winners"]}, {"duration_huber"})
        with (self.root / "comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6 * 3 * 2)
        self.assertEqual({row["predictor"] for row in rows}, {"model", "constant_rate_baseline"})
        self.assertIn("home_bias", rows[0])
        markdown = (self.root / "RESULTS.md").read_text()
        for text in ("dev joint MSE only", "same-season final", "same game", "15 seconds", "single-seed", "Constant-rate baseline"):
            self.assertIn(text, markdown)
        for name in ("learning_curves.png", "duration_buckets.png"):
            self.assertEqual((self.root / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_partial_or_pending_test_evaluation_is_explicit(self):
        self.make_run("chronological", "duration_huber", .2)
        self.make_run("chronological", "poisson", .3, test_offset=.1)
        result = run(self.root)
        self.assertEqual(result["test_evaluated_runs"], 1)
        self.assertIn("Test evaluation is available for 1 of 2", (self.root / "RESULTS.md").read_text())

    def test_mismatched_baselines_are_rejected(self):
        self.make_run("chronological", "duration_huber", .2)
        directory = self.make_run("chronological", "poisson", .3)
        path = directory / "config.json"
        config = json.loads(path.read_text())
        config["baseline_rates_per_minute"] = [1., 2.]
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "baseline_rates_per_minute"):
            run(self.root)

    def test_empty_root_does_not_emit_a_report(self):
        with self.assertRaisesRegex(ValueError, "No completed"):
            run(self.root)
        self.assertFalse((self.root / "RESULTS.md").exists())


if __name__ == "__main__":
    unittest.main()
