"""Numerical contracts for rate scaling and game-clustered evaluation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_five_minute_windows.metrics import (
    calibration_bins, game_bootstrap_improvement, regression_metrics,
)


class MetricsTests(unittest.TestCase):
    def test_rate_scaling_and_game_weighting(self):
        result = regression_metrics([0., 0., 0.], [1., 1., 3.], ["a", "a", "b"], constant=0.)
        self.assertAlmostEqual(result["mse"], 11./3.)
        self.assertAlmostEqual(result["rate_mse"], 11./75.)
        self.assertAlmostEqual(result["rate_rmse"], result["rmse"]/5.)
        self.assertAlmostEqual(result["mean_game_mse"], 5.)
        self.assertEqual(result["r2"], 0.)
        self.assertIsNone(result["pearson_r"])
        self.assertEqual(result["constant_baseline"]["games"], 2)

    def test_prediction_groups_preserve_ties(self):
        rows = calibration_bins([1., 1., 1.], [0., 2., 4.])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["count"], 3)
        self.assertEqual(rows[0]["observed_mean"], 2.)
        rows = calibration_bins(np.arange(20), np.arange(20), bins=4)
        self.assertEqual(sum(row["count"] for row in rows), 20)
        self.assertTrue(all(row["predicted_mean"] == row["observed_mean"] for row in rows))

    def test_bootstrap_resamples_games_and_is_deterministic(self):
        # Both games have the same improvement per row. Resampling whole games
        # therefore has a zero-width interval despite different game lengths.
        args = ([0., 0., 0.], [1., 1., 1.], ["a", "a", "b"], 2.)
        first = game_bootstrap_improvement(*args, replicates=100, seed=3)
        self.assertEqual(first, game_bootstrap_improvement(*args, replicates=100, seed=3))
        self.assertEqual(first["unit"], "game")
        self.assertEqual(first["mse_improvement_ci95"], [0., 0.])
        perfect = game_bootstrap_improvement([1., 1., 1.], args[1], args[2], 0., replicates=100)
        self.assertEqual(perfect["mse_improvement_ci95"], [1., 1.])

    def test_invalid_and_degenerate_inputs(self):
        with self.assertRaises(ValueError):
            regression_metrics([0.], [np.nan], ["game"])
        with self.assertRaises(ValueError):
            regression_metrics([0.], [0.], [""])
        with self.assertRaises(ValueError):
            regression_metrics([0.], [0.], ["game"], constant=True)
        result = regression_metrics([1., 1.], [1., 1.], ["a", "b"])
        self.assertEqual(result["mse"], 0.)
        self.assertIsNone(result["r2"])
        self.assertIsNone(result["pearson_r"])

    def test_report_uses_saved_predictions_without_checkpoints(self):
        from experiments.stints_five_minute_windows.report import ORDER, write_report
        target = np.array([-2., -1., 1., 2.])
        games = np.array(["a", "a", "b", "b"])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for variant in ORDER:
                folder = output/variant
                folder.mkdir()
                prediction = target*.2
                measured = regression_metrics(prediction, target, games, constant=0.)
                row = dict(variant=variant, best_epoch=2, parameter_count=123,
                           train=measured, dev=measured)
                (folder/"metrics.json").write_text(json.dumps(row))
                (folder/"test_metrics.json").write_text(json.dumps(measured))
                (folder/"config.json").write_text(json.dumps(dict(train_mean=0.)))
                (folder/"history.csv").write_text("epoch,mse,val_mse\n0,3,3.1\n1,2,2.1\n")
                np.savez(folder/"test_predictions.npz", predictions=prediction, target=target, game_ids=games)
            report = write_report(output, bootstrap_replicates=20)
            self.assertEqual(report["status"], "complete")
            self.assertFalse(report["test_inference_performed"])
            self.assertEqual(len(report["models"]), 4)
            self.assertNotIn("test", json.loads((output/ORDER[0]/"metrics.json").read_text()))
            for name in ("RESULTS.md", "report_summary.json", "comparison.png", "learning_curves.png", "calibration.png"):
                self.assertGreater((output/name).stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
