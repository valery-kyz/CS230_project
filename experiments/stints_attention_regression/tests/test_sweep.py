"""Offline sweep checks; fake subprocesses write tiny completed training runs."""
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_attention_regression import sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.data = self.root / "data"
        self.data.mkdir()
        for name in sweep.INPUT_FILES:
            (self.data / name).write_bytes(b"small synthetic input")
        (self.data / "summary.json").write_text(json.dumps({"stint_policy": "all", "excluded_stints": 0}))
        self.output = self.root / "sweep"
        self.config = json.loads((sweep.EXPERIMENT / "config.json").read_text())
        self.grid = dict(short_stint_weights=[1., .8], garbage_time_weights=[1.])

    def complete_run(self, command, **kwargs):
        self.assertEqual(command[:4], [sweep.sys.executable, "-u", "-m", "experiments.stints_attention_regression.train"])
        self.assertFalse(kwargs["check"])
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        directory = Path(command[command.index("--output-dir") + 1])
        config = json.loads(Path(command[command.index("--config") + 1]).read_text())
        self.assertEqual(Path(command[command.index("--data-dir") + 1]), self.data)
        directory.mkdir()
        record = dict(config, data_dir=str(self.data), objective="point_difference",
                      input_sha256=sweep.input_snapshot(self.data), parameter_count=51713)
        (directory / "config.json").write_text(json.dumps(record))
        (directory / "best.keras").write_bytes(b"fake checkpoint")
        mse = 4. + config["loss_config"]["short_stint_weight"]

        def measured(value):
            return dict(examples=3, mse=value, rmse=value ** .5, mae=1., weighted_mse=value)

        metrics = dict(best_epoch=3, test_evaluated=False, checkpoint_metric="val_mse",
                       train=dict(model=measured(3.), constant_baseline=measured(6.)),
                       dev=dict(model=measured(mse), constant_baseline=measured(7.)))
        (directory / "metrics.json").write_text(json.dumps(metrics))
        return subprocess.CompletedProcess(command, 0)

    def run_sweep(self, **kwargs):
        return sweep.run_sweep(self.data, self.output, self.config, self.grid, **kwargs)

    def test_default_plan_has_nine_weight_pairs_and_neutral_baseline_first(self):
        plan = sweep.build_plan(self.data, self.config)
        self.assertEqual(len(plan["runs"]), 9)
        self.assertEqual(plan["runs"][0]["run_id"], "short_1_garbage_1_dropout_0p1_lr_0p001_seed_42")
        self.assertEqual(plan["grid"]["short_stint_weights"], [1., .8, .5])
        self.assertEqual(plan["grid"]["garbage_time_weights"], [1., .8, .5])
        self.assertTrue(all("test" not in name for name in plan["input_sha256"]))
        expanded = sweep.build_plan(self.data, self.config,
            dict(short_stint_weights=[.8], garbage_time_weights=[.5], dropouts=[0., .1],
                 learning_rates=[.001, .002], seeds=[42, 43]))
        self.assertEqual(len(expanded["runs"]), 8)

    def test_plan_only_writes_all_configs_without_launching_training(self):
        with patch.object(sweep.subprocess, "run") as train:
            result = self.run_sweep(plan_only=True)
        train.assert_not_called()
        self.assertEqual(result["completed_runs"], 0)
        self.assertEqual(len(list((self.output / "configs").glob("*.json"))), 2)
        self.assertTrue((self.output / "sweep_plan.json").is_file())

    def test_runs_sequentially_ranks_dev_mse_and_reuses_completed_runs(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.complete_run) as train:
            result = self.run_sweep()
        self.assertEqual(train.call_count, 2)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["completed_runs"], 2)
        self.assertEqual(result["best_run"]["short_stint_weight"], .8)
        self.assertEqual(result["selected_configuration"]["dev_mse_mean"], 4.8)
        self.assertTrue((self.output / "leaderboard.csv").is_file())
        with patch.object(sweep.subprocess, "run") as train:
            resumed = self.run_sweep(resume=True)
        train.assert_not_called()
        self.assertEqual(resumed["best_run"], result["best_run"])

    def test_reuses_separately_completed_baseline_without_an_existing_plan(self):
        run = sweep.build_plan(self.data, self.config, self.grid)["runs"][0]
        directory = self.output / "runs" / run["run_id"]
        directory.parent.mkdir(parents=True)
        config_path = self.root / "baseline_config.json"
        config_path.write_text(json.dumps(run["config"]))
        self.complete_run([sweep.sys.executable, "-u", "-m", "experiments.stints_attention_regression.train",
                           "--config", str(config_path), "--data-dir", str(self.data), "--output-dir", str(directory)],
                          check=False, stderr=subprocess.STDOUT)
        with patch.object(sweep.subprocess, "run", side_effect=self.complete_run) as train:
            result = self.run_sweep(resume=True)
        self.assertEqual(train.call_count, 1)
        self.assertEqual(result["completed_runs"], 2)

    def test_incomplete_attempt_is_preserved_and_retry_uses_a_fresh_directory(self):
        self.run_sweep(plan_only=True)
        run_id = json.loads((self.output / "sweep_plan.json").read_text())["runs"][0]["run_id"]
        partial = self.output / "runs" / run_id
        partial.mkdir()
        sentinel = partial / "partial.txt"
        sentinel.write_text("preserve me")
        with patch.object(sweep.subprocess, "run", side_effect=self.complete_run):
            self.run_sweep(resume=True)
        self.assertEqual(sentinel.read_text(), "preserve me")
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual(status["runs"][run_id]["attempts"][0]["status"], "incomplete")
        self.assertEqual(status["runs"][run_id]["attempts"][-1]["attempt"], 2)
        self.assertTrue(status["runs"][run_id]["output_dir"].endswith("_attempt2"))

    def test_failed_subprocess_is_recorded_and_resumed_without_overwriting_log(self):
        with patch.object(sweep.subprocess, "run", return_value=subprocess.CompletedProcess([], 7)):
            with self.assertRaisesRegex(RuntimeError, "exited 7"):
                self.run_sweep()
        failed = json.loads((self.output / "status.json").read_text())
        self.assertEqual(failed["status"], "failed")
        first = next(iter(failed["runs"].values()))
        self.assertEqual(first["attempts"][0]["returncode"], 7)
        first_log = Path(first["attempts"][0]["log"])
        with patch.object(sweep.subprocess, "run", side_effect=self.complete_run):
            self.run_sweep(resume=True)
        self.assertTrue(first_log.exists())
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual(next(iter(status["runs"].values()))["attempts"][-1]["attempt"], 2)

    def test_resume_rejects_config_or_data_changes(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.complete_run):
            self.run_sweep()
        path = next((self.output / "runs").glob("*/config.json"))
        record = json.loads(path.read_text())
        record["model_config"]["dropout"] = .3
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.run_sweep(resume=True)
        (self.data / "train.npz").write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "data changed"):
            self.run_sweep(resume=True)

    def test_sweep_lock_prevents_a_concurrent_runner(self):
        self.output.mkdir()
        with (self.output / "sweep.lock").open("a+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "sweep lock"):
                self.run_sweep(resume=True)


if __name__ == "__main__":
    unittest.main()
