"""The once-shuffled comparison uses matched completed runs and their baselines."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from experiments.stints_attention_regression.shuffle_report import report


class ShuffleReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.make_run("attention_players_only", False, train_mse=8.0, dev_mse=9.0)
        self.make_run("attention_with_context", True, train_mse=7.0, dev_mse=8.0)

    @staticmethod
    def measured(mse):
        return dict(mse=mse, rmse=mse ** 0.5, mae=(mse ** 0.5) * 0.8)

    def make_run(self, folder, context, train_mse, dev_mse):
        directory = self.root / folder
        directory.mkdir()
        config = dict(
            objective="point_difference", model_config={"use_context": context, "dropout": 0.1},
            parameter_count=51716 if context else 51713, seed=42, split_seed=43,
            data_dir="/synthetic/once_shuffled", input_sha256={"train.npz": "b" * 64, "dev.npz": "c" * 64},
            split_policy="random_stint_once", split_manifest_id="a" * 64,
            shuffle_once=True, training_order="fixed", shuffle_each_epoch=False,
            training_rows_shuffled_each_epoch=False, training_shuffle_mode="preserve_input_order",
            training_shuffle_seed=None, checkpoint_metric="val_mse", test_used_during_training=False,
        )
        (directory / "config.json").write_text(json.dumps(config))
        metrics = dict(
            best_epoch=2, home_advantage=0.1, checkpoint_metric="val_mse", test_evaluated=False,
            train=dict(model=self.measured(train_mse), constant_baseline=self.measured(10.0)),
            dev=dict(model=self.measured(dev_mse), constant_baseline=self.measured(12.0)),
        )
        (directory / "metrics.json").write_text(json.dumps(metrics))
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", "mse", "val_mse"])
            writer.writerow([0, train_mse + 2, dev_mse + 1])
            writer.writerow([1, train_mse, dev_mse])

    def test_matched_comparison_uses_new_split_baselines_and_outputs_plot(self):
        summary = report(self.root)
        self.assertEqual(summary["best_model"], "with_context")
        self.assertFalse(summary["test_evaluated"])
        self.assertEqual(summary["protocol"]["split_policy"], "random_stint_once")
        self.assertAlmostEqual(summary["models"]["players_only"]["dev"]["relative_mse_improvement"], 0.25)
        self.assertAlmostEqual(summary["models"]["with_context"]["dev"]["relative_mse_improvement"], 1 / 3)
        self.assertAlmostEqual(summary["context_relative_dev_mse_improvement"], 1 / 9)
        self.assertEqual(summary["context_minus_players_dev_mse"], -1.0)
        output = self.root / "report"
        self.assertEqual(json.loads((output / "summary.json").read_text()), summary)
        with (output / "comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["model"] for row in rows], ["players_only", "with_context"])
        self.assertAlmostEqual(float(rows[0]["dev_mse_improvement_pct"]), 25.0)
        self.assertEqual((output / "learning_curves.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_different_data_or_other_hyperparameters_are_rejected(self):
        path = self.root / "attention_with_context/config.json"
        original = json.loads(path.read_text())
        for field in ("input_sha256", "split_manifest_id", "dropout"):
            with self.subTest(field=field):
                config = json.loads(json.dumps(original))
                if field == "input_sha256":
                    config[field]["train.npz"] = "d" * 64
                elif field == "split_manifest_id":
                    config[field] = "e" * 64
                else:
                    config["model_config"][field] = 0.2
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "matching"):
                    report(self.root)
        self.assertFalse((self.root / "report").exists())

    def test_epoch_reshuffling_or_test_evaluation_cannot_be_reported_as_this_protocol(self):
        directory = self.root / "attention_with_context"
        config = json.loads((directory / "config.json").read_text())
        config["shuffle_each_epoch"] = True
        (directory / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "fixed epoch order"):
            report(self.root)
        config["shuffle_each_epoch"] = False
        (directory / "config.json").write_text(json.dumps(config))
        metrics = json.loads((directory / "metrics.json").read_text())
        metrics["test_evaluated"] = True
        (directory / "metrics.json").write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "without test evaluation"):
            report(self.root)

    def test_missing_completion_or_nonfinite_history_is_rejected(self):
        directory = self.root / "attention_with_context"
        history = directory / "history.csv"
        history.write_text("epoch,mse,val_mse\n0,nan,9\n1,7,8\n")
        with self.assertRaisesRegex(ValueError, "nonfinite learning curves"):
            report(self.root)
        (directory / "metrics.json").unlink()
        with self.assertRaisesRegex(ValueError, "Both completed runs are required"):
            report(self.root)


if __name__ == "__main__":
    unittest.main()
