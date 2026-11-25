from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_outcome_labels.metrics import score_metrics
from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_small_team import data, report, run, train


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
        self.specs = run.specifications((1e-4, 1e-3, 1e-2))

    def fill(self, root, directory, config, group, specs=run.SPECIFICATIONS):
        for output, values in run.entries(root, config, specs):
            if values["experiment_name"] != group:
                continue
            output.mkdir(parents=True, exist_ok=True)
            saved = values | dict(data_dir=str(directory), sample_unit="game", split_seed=42,
                input_sha256={"source":"frozen"}, test_used_during_training=False,
                checkpoint_metric="val_outcome_bce", loss="binary_crossentropy", auxiliary_losses=[],
                minute_share_input=True, initial_weight_sha256=f"seed-{values['seed']}", parameter_count=18198)
            train.base.write_json(output/"config.json", saved)
            train.base.write_json(output/"vocabulary.json", {"1":1})
            train.base.write_json(output/"team_vocabulary.json", {"100":1, "200":2})
            (output/"best.keras").write_bytes(b"checkpoint")
            train.base.write_json(output/"metrics.json", dict(best_epoch=1, epochs_completed=1,
                test_evaluated=False, train=dict(metrics=dict(examples=5)), dev=dict(metrics=dict(examples=5))))

    def test_all_eighteen_models_freeze_before_test_and_team_mapping_drift_is_rejected(self):
        def evaluate(output, cache=None):
            frozen = source.read(self.root/"frozen_models.json")
            self.assertEqual(frozen["runs"], 18)
            self.assertEqual(len(frozen["files_sha256"]), 72)
            metrics = source.read(output/"metrics.json")
            metrics.update(test_evaluated=True, test=dict(metrics=dict(examples=5)))
            train.base.write_json(output/"metrics.json", metrics)
        with patch.object(run, "fit_group", side_effect=self.fill), \
             patch.object(data, "load_cache", return_value="test") as loader, \
             patch.object(train, "evaluate", side_effect=evaluate) as evaluator, \
             patch.object(report, "run", return_value={}):
            run.run(self.root, self.directory, self.config, parallel=False, kernel_grid=(1e-4,1e-3,1e-2))
            self.assertEqual(evaluator.call_count, 18)
            loader.assert_called_once_with(self.directory, training=False)
        output, values = run.entries(self.root, self.config, self.specs)[0]
        cache = dict(hashes={"source":"frozen"}, vocabulary={"1":1}, team_vocabulary={"100":1,"200":2})
        run.completed(output, self.directory, values, cache)
        with self.assertRaisesRegex(ValueError, "inputs or identities changed"):
            run.completed(output, self.directory, values, cache | dict(team_vocabulary={"100":2,"200":1}))
        train.base.write_json(output/"team_vocabulary.json", {"100":2,"200":1})
        with self.assertRaisesRegex(ValueError, "Frozen models changed"):
            run.freeze(self.root, self.directory, self.config, self.specs)

    def test_partial_matrix_cannot_freeze_and_invalid_grid_is_rejected(self):
        self.fill(self.root, self.directory, self.config, self.specs[0]["experiment_name"], self.specs)
        with self.assertRaisesRegex(ValueError, "all declared fits"):
            run.freeze(self.root, self.directory, self.config, self.specs)
        for grid in ((), (1e-3,1e-3), (-1,), (float("nan"),), (float("inf"),), (True,)):
            with self.assertRaises(ValueError):
                run.specifications(grid)

    def test_report_selects_dev_l2_and_same_l2_control_despite_better_test_elsewhere(self):
        for spec in self.specs:
            self.fill(self.root, self.directory, self.config, spec["experiment_name"], self.specs)
        points = np.array([[110,100], [100,105], [105,101], [98,115], [106,101]], np.float32)
        outcomes = (points[:,0] > points[:,1]).astype(np.float32)
        for output, values in run.entries(self.root, self.config, self.specs):
            l2 = values["model_config"]["kernel_l2"]
            metrics = source.read(output/"metrics.json") | dict(test_evaluated=True)
            for partition in ("train","dev","test"):
                # Dev chooses team+0.001, test would choose +0.01. The independently best
                # no-team control is +0.0001, but the team ablation must match +0.001.
                strength = (.85 if l2 == .01 else .6) if partition == "test" else (
                    .8 if not values["team_disabled"] and l2 == .001 else
                    .75 if values["team_disabled"] and l2 == .0001 else .7)
                scores = np.where(outcomes == 1,strength,1-strength)
                metrics[partition] = dict(metrics=score_metrics(points,scores),
                    baseline=score_metrics(points,np.full(5,.6)))
                np.savez(output/f"{partition}_predictions.npz",points=points,outcome=outcomes[:,None],
                    score=scores[:,None],minutes=np.full((5,1),48,np.float32),
                    game_ids=np.array([f"{partition}-g{i}" for i in range(5)]),stint_ids=np.full(5,"whole_game"))
            train.base.write_json(output/"metrics.json",metrics)
            (output/"history.csv").write_text("epoch,outcome_bce,val_outcome_bce\n0,0.6,0.7\n")
        train.base.write_json(self.root/"matrix.json", dict(config=self.config, data_dir=str(self.directory),
            split_seed=42,split_counts=dict(train=5,dev=5,test=5),specifications=self.specs,
            seeds=list(run.SEEDS),expected_runs=18))
        result = report.run(self.root,reference_root=None,repeats=30)
        self.assertEqual(result["winner"]["experiment_name"],"player_team_l2_0p001")
        self.assertEqual(result["matched_control"]["experiment_name"],"player_only_l2_0p001")
        self.assertEqual(result["test_evaluated_runs"],18)
        self.assertGreater(Path(result["overview"]).stat().st_size,10000)
        output,_ = run.entries(self.root,self.config,self.specs)[0]
        saved = source.read(output/"config.json")
        train.base.write_json(output/"config.json",saved | dict(minute_share_input=False))
        with self.assertRaisesRegex(ValueError,"BCE/team/minute"):
            report.discover(self.root)
        train.base.write_json(output/"config.json",saved)
        train.base.write_json(output/"team_vocabulary.json",{"100":2,"200":1})
        with self.assertRaisesRegex(ValueError,"vocabularies differ"):
            report.discover(self.root)


if __name__ == "__main__":
    unittest.main()
