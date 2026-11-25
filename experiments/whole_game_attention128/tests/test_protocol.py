from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.whole_game_player_vectors import data
from experiments.stints_outcome_labels.metrics import score_metrics
from experiments.whole_game_attention128 import run, train, report


class ProtocolTests(unittest.TestCase):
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
                test_used_during_training=False, checkpoint_metric="val_outcome_bce", loss="binary_crossentropy",
                auxiliary_losses=[], minute_share_input=True, actual_coplay_used=False,
                initial_weight_sha256=f"{group}-{values['seed']}",
                initial_components={name:f"seed-{values['seed']}" for name in (
                    "player_embeddings", "player_encoder", "outcome_head", "home_logit")},
                parameter_count=1000, model_input_names=sorted(train.INPUT_NAMES))
            train.base.write_json(output/"config.json", saved)
            train.base.write_json(output/"vocabulary.json", {"1":1})
            (output/"best.keras").write_bytes(b"checkpoint")
            train.base.write_json(output/"metrics.json", dict(best_epoch=1, epochs_completed=1,
                test_evaluated=False, train=dict(metrics=dict(examples=5)), dev=dict(metrics=dict(examples=5))))

    def test_twelve_models_freeze_before_test_and_checkpoint_drift_blocks_resume(self):
        def evaluate(output, cache=None):
            frozen = data.read(self.root/"frozen_models.json")
            self.assertEqual(frozen["runs"], 12)
            self.assertEqual(len(frozen["files_sha256"]), 36)
            m = data.read(output/"metrics.json")
            m.update(test_evaluated=True, test=dict(metrics=dict(examples=5)))
            train.base.write_json(output/"metrics.json", m)
        with patch.object(run, "fit_group", side_effect=self.fill), patch.object(data, "load_cache", return_value="test") as loader, \
             patch.object(train, "evaluate", side_effect=evaluate) as evaluator, patch.object(report, "run", return_value={}):
            run.run(self.root, self.directory, self.config, parallel=False)
            self.assertEqual(evaluator.call_count, 12)
            loader.assert_called_once_with(self.directory, training=False)
        output,_ = run.entries(self.root, self.config)[0]
        (output/"best.keras").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Frozen model"):
            run.freeze(self.root, self.directory, self.config)

    def test_report_selects_dev_winner_and_checks_bce_and_minute_provenance(self):
        for spec in run.SPECIFICATIONS:
            self.fill(self.root, self.directory, self.config, spec["experiment_name"])
        points = np.array([[110,100], [100,105], [105,101], [98,115], [106,101]], np.float32)
        outcomes = (points[:, 0] > points[:, 1]).astype(np.float32)
        dev = dict(mlp_32=.65, mlp_128=.7, set_128=.8, cross_128=.75)
        test = dict(mlp_32=.9, mlp_128=.8, set_128=.55, cross_128=.7)
        for output, values in run.entries(self.root, self.config):
            metrics = data.read(output/"metrics.json")
            metrics["test_evaluated"] = True
            for partition in ("train", "dev", "test"):
                strength = (test if partition == "test" else dev)[values["experiment_name"]]
                scores = np.where(outcomes == 1, strength, 1-strength)
                metrics[partition] = dict(metrics=score_metrics(points, scores), baseline=score_metrics(points, np.full(5, .6)))
                np.savez(output/f"{partition}_predictions.npz", points=points, outcome=outcomes[:, None],
                    score=scores[:, None], minutes=np.full((5,1),48,np.float32),
                    game_ids=np.array([f"{partition}-g{i}" for i in range(5)]), stint_ids=np.full(5,"whole_game"))
            train.base.write_json(output/"metrics.json", metrics)
            (output/"history.csv").write_text("epoch,outcome_bce,val_outcome_bce\n0,0.6,0.7\n")
        train.base.write_json(self.root/"matrix.json", dict(data_dir=str(self.directory), split_seed=42,
            split_counts=dict(train=5,dev=5,test=5), specifications=list(run.SPECIFICATIONS), seeds=list(run.SEEDS), expected_runs=12))
        result = report.run(self.root, reference_root=None, repeats=50)
        self.assertEqual(result["run_count"], 12)
        self.assertEqual(result["winner"]["experiment_name"], "set_128")
        group = {g["experiment_name"]:g for g in result["groups"]}
        self.assertGreater(group["set_128"]["test_outcome_bce_mean"], group["mlp_128"]["test_outcome_bce_mean"])
        self.assertGreater(Path(result["overview"]).stat().st_size,10000)
        output,_ = run.entries(self.root,self.config)[0]
        saved = data.read(output/"config.json")
        train.base.write_json(output/"config.json", saved | dict(auxiliary_losses=["poisson"]))
        with self.assertRaisesRegex(ValueError,"BCE/minute"):
            report.run(self.root,reference_root=None,repeats=5)
        train.base.write_json(output/"config.json", saved | dict(minute_share_input=False))
        with self.assertRaisesRegex(ValueError,"BCE/minute"):
            report.run(self.root,reference_root=None,repeats=5)


if __name__ == "__main__":
    unittest.main()
