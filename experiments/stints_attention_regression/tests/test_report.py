"""Reports honor active attempts and compare completed runs by dev MSE."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_attention_regression.report import _history, _plot_curves, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.write_json(self.root / "sweep_plan.json", {
            "runs": [{"run_id": name} for name in ("neutral", "discount", "pending")],
        })
        self.write_json(self.root / "status.json", {
            "runs": {
                "neutral": {"status": "completed", "output_dir": "runs/neutral_attempt2"},
                "discount": {"status": "completed", "output_dir": "runs/discount"},
                "pending": {"status": "running", "output_dir": "runs/pending_attempt2"},
                "unplanned": {"status": "completed", "output_dir": "runs/unplanned"},
            },
        })
        # Misleading stale/unplanned metrics must never enter the ranking.
        self.make_run("neutral", 1.0, 1.0, 0.01)
        self.make_run("pending", 0.5, 0.5, 0.01)
        self.make_run("unplanned", 0.5, 0.8, 0.01)
        self.make_run("neutral_attempt2", 1.0, 1.0, 4.0)
        self.make_run("discount", 0.8, 0.5, 3.0)

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def make_run(self, name, alpha, beta, dev_mse):
        directory = self.root / "runs" / name
        self.write_json(directory / "config.json", {
            "objective": "point_difference", "seed": 42, "learning_rate": 0.001,
            "model_config": {"dropout": 0.1},
            "loss_config": {"short_stint_weight": alpha, "garbage_time_weight": beta},
        })
        model_metrics = dict(mse=dev_mse, rmse=dev_mse ** 0.5,
                             mae=1.0, weighted_mse=dev_mse * 0.9)
        self.write_json(directory / "metrics.json", {
            "best_epoch": 2, "home_advantage": 0.1,
            "train": {"model": model_metrics},
            "dev": {"model": model_metrics, "constant_baseline": {"mse": 6.0}},
        })
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", "mse", "val_mse", "loss", "val_loss"])
            writer.writerow([0, dev_mse + 2, dev_mse + 1,
                             (dev_mse + 2) * 0.5, (dev_mse + 1) * 0.8])
            writer.writerow([1, dev_mse + 1, dev_mse,
                             (dev_mse + 1) * 0.5, dev_mse * 0.8])

    def test_reports_only_current_completed_planned_runs(self):
        rows = report(self.root)
        self.assertEqual([row["run_id"] for row in rows], ["discount", "neutral"])
        self.assertEqual([row["dev_mse"] for row in rows], [3.0, 4.0])
        self.assertEqual([row["rank"] for row in rows], [1, 2])
        self.assertTrue(rows[1]["run_dir"].endswith("neutral_attempt2"))
        output = self.root / "report"
        with (output / "report.csv").open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual([row["run_id"] for row in saved], ["discount", "neutral"])
        self.assertEqual(saved[0]["best_epoch"], "2")
        for name in ("dev_mse_grid.png", "learning_curves.png", "weighted_loss_curves.png", "ranking.png"):
            self.assertEqual((output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_weighted_curves_use_distinct_loss_series(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.axes import Axes

        history = _history(self.root / "runs/discount/history.csv")
        row = dict(run_id="discount", best_epoch=2,
                   short_stint_weight=0.8, garbage_time_weight=0.5)
        original_plot = Axes.plot
        with patch.object(Axes, "plot", autospec=True, side_effect=original_plot) as plotted:
            _plot_curves([row], {"discount": history}, self.root / "weighted.png", "Single seed 42",
                         weighted=True)
        np.testing.assert_allclose(plotted.call_args_list[0].args[2], [2.5, 2.0])
        np.testing.assert_allclose(plotted.call_args_list[1].args[2], [3.2, 2.4])
        self.assertFalse(np.array_equal(history[:, 1], history[:, 3]))
        self.assertFalse(np.array_equal(history[:, 2], history[:, 4]))

    def test_no_completed_runs_raises_without_creating_report(self):
        self.write_json(self.root / "status.json", {"runs": {}})
        with self.assertRaisesRegex(ValueError, "No completed planned runs"):
            report(self.root)
        self.assertFalse((self.root / "report").exists())

    def test_nonfinite_metrics_are_rejected(self):
        path = self.root / "runs/discount/metrics.json"
        metrics = json.loads(path.read_text())
        metrics["dev"]["model"]["mse"] = float("nan")
        self.write_json(path, metrics)
        with self.assertRaisesRegex(ValueError, "Nonfinite JSON"):
            report(self.root)

    def test_nonfinite_weighted_or_unweighted_history_is_rejected(self):
        path = self.root / "runs/discount/history.csv"
        original = path.read_text()
        for column in ("mse", "val_mse", "loss", "val_loss"):
            with self.subTest(column=column):
                with path.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                rows[0][column] = "nan"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(ValueError, "Invalid learning-curve values"):
                    report(self.root)
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()
