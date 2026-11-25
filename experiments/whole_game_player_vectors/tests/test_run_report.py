from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_outcome_labels.metrics import score_metrics
from experiments.whole_game_player_vectors import run, train, data, report


class RunReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()/"output"
        self.directory = Path(temporary.name).resolve()/"input"
        self.directory.mkdir()
        train.base.write_json(self.directory/"split_manifest.json", dict(protocol="random_game_permutation",
            seed=42, split_game_counts=dict(train=5, dev=5, test=5)))
        self.config = train.validate_config(dict(epochs=1))

    def fill(self, root, directory, config, group):
        for output, values in run.entries(root, config):
            if values["experiment_name"] != group:
                continue
            output.mkdir(parents=True, exist_ok=True)
            saved = values | dict(data_dir=str(directory), sample_unit="game", split_policy="random_game_permutation",
                split_seed=42, input_sha256={"source":"frozen"}, uses_fixed_player_statistics=True,
                test_used_during_training=False, checkpoint_metric="val_outcome_bce",
                initial_weight_sha256=f"seed-{values['seed']}", initial_multitask_sha256=f"seed-{values['seed']}",
                model_input_names=["home_stats", "away_stats", "home_ids", "away_ids", "home_weights", "away_weights", "minutes"])
            train.base.write_json(output/"config.json", saved)
            train.base.write_json(output/"vocabulary.json", {"1":1})
            for name in ("best.keras", "best_multitask.keras"):
                (output/name).write_bytes(b"checkpoint")
            train.base.write_json(output/"metrics.json", dict(experiment_name=group, best_epoch=1,
                epochs_completed=1, test_evaluated=False, train=dict(metrics=dict(examples=5)), dev=dict(metrics=dict(examples=5))))

    def test_all_nine_models_are_locked_before_any_test_and_changed_weights_are_rejected(self):
        def evaluate(output, cache=None):
            marker = data.read(self.root/"frozen_models.json")
            self.assertEqual(marker["runs"], 9)
            self.assertEqual(len(marker["files_sha256"]), 36)
            m = data.read(output/"metrics.json")
            m.update(test_evaluated=True, test=dict(metrics=dict(examples=5)))
            train.base.write_json(output/"metrics.json", m)
        with patch.object(run, "fit_group", side_effect=self.fill), patch.object(data, "load_cache", return_value="test") as loader, \
             patch.object(train, "evaluate", side_effect=evaluate) as evaluator, patch.object(report, "run", return_value={}):
            run.run(self.root, self.directory, self.config, parallel=False)
            self.assertEqual(evaluator.call_count, 9)
            loader.assert_called_once_with(self.directory, training=False)
        output, _ = run.entries(self.root, self.config)[0]
        (output/"best.keras").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frozen model changed"):
            run.freeze(self.root, self.directory, self.config)

    def test_report_preserves_worse_combined_results_and_rejects_changed_features(self):
        for spec in run.SPECIFICATIONS:
            self.fill(self.root, self.directory, self.config, spec["experiment_name"])
        points = np.array([[110,100], [100,105], [105,101], [98,115], [106,101]], np.float32)
        outcomes = (points[:, 0] > points[:, 1]).astype(np.float32)
        games = np.array([f"g{i}" for i in range(5)])
        for output, values in run.entries(self.root, self.config):
            strength = .65 if values["experiment_name"] == "combined" else .75
            scores = np.where(outcomes == 1, strength, 1-strength)
            metrics = data.read(output/"metrics.json")
            metrics["test_evaluated"] = True
            for partition in ("train", "dev", "test"):
                metrics[partition] = dict(metrics=score_metrics(points, scores), baseline=score_metrics(points, np.full(5, .6)))
                np.savez(output/f"{partition}_predictions.npz", points=points, outcome=outcomes[:, None],
                    score=scores[:, None], minutes=np.full((5,1), 48, np.float32),
                    game_ids=np.char.add(partition, games), stint_ids=np.full(5, "whole_game"))
            train.base.write_json(output/"metrics.json", metrics)
        train.base.write_json(self.root/"matrix.json", dict(data_dir=str(self.directory), split_seed=42,
            split_counts=dict(train=5, dev=5, test=5), specifications=list(run.SPECIFICATIONS), seeds=list(run.SEEDS), expected_runs=9))
        result = report.run(self.root, reference_root=None, repeats=50)
        self.assertEqual(result["run_count"], 9)
        self.assertEqual(result["test_evaluated_runs"], 9)
        self.assertTrue(all(x["paired_test"]["outcome_bce"]["delta"] > 0 for x in result["comparisons"]))
        self.assertGreater(Path(result["overview"]).stat().st_size, 10000)
        output, _ = run.entries(self.root, self.config)[0]
        saved = data.read(output/"config.json")
        saved["model_config"]["player_embedding_dim"] = 8
        train.base.write_json(output/"config.json", saved)
        with self.assertRaisesRegex(ValueError, "507 fixed"):
            report.run(self.root, reference_root=None, repeats=5)


if __name__ == "__main__":
    unittest.main()
