from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import numpy as np

from experiments.stints_outcome_labels.metrics import score_metrics
from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_small_team import data, train
from experiments.whole_game_team_season import report, run


class SeasonProtocolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()/"output"
        self.directory = Path(temporary.name).resolve()/"input"
        self.directory.mkdir()
        train.base.write_json(self.directory/"split_manifest.json",dict(protocol="random_game_permutation",
            seed=42,split_game_counts=dict(train=5,dev=5,test=5)))
        self.config = run.configuration(dict(epochs=1))

    def fill(self, root, directory, config, group):
        for output, values, scope in run.entries(root,config):
            if values["experiment_name"] != group:
                continue
            vocabulary = ({"100":1,"200":2} if scope == "global" else {
                "2020-21|100":1,"2020-21|200":2,"2021-22|100":3,"2021-22|200":4})
            output.mkdir(parents=True,exist_ok=True)
            saved = values | dict(data_dir=str(directory),sample_unit="game",split_seed=42,
                input_sha256={"source":"frozen"},team_training_audit_sha256="trainsha",
                test_used_during_training=False,checkpoint_metric="val_outcome_bce",
                loss="binary_crossentropy",auxiliary_losses=[],minute_share_input=True,
                initial_weight_sha256=f"{scope}-seed-{values['seed']}",
                initial_components={component:f"seed-{values['seed']}" for component in run.COMPONENTS},
                parameter_count=1000+4*len(vocabulary),team_scope=scope,team_vocabulary_size=len(vocabulary))
            train.base.write_json(output/"config.json",saved)
            train.base.write_json(output/"vocabulary.json",{"1":1})
            train.base.write_json(output/"team_vocabulary.json",vocabulary)
            (output/"best.keras").write_bytes(b"checkpoint")
            train.base.write_json(output/"metrics.json",dict(best_epoch=1,epochs_completed=1,
                test_evaluated=False,train=dict(metrics=dict(examples=5)),dev=dict(metrics=dict(examples=5))))

    def test_all_six_fits_freeze_before_test_with_separate_scope_caches(self):
        def evaluate(output, cache=None):
            marker = source.read(self.root/"frozen_models.json")
            self.assertEqual(marker["runs"],6)
            self.assertEqual(len(marker["files_sha256"]),24)
            scope = source.read(output/"config.json")["team_scope"]
            self.assertEqual(cache,scope)
            metrics = source.read(output/"metrics.json")
            metrics.update(test_evaluated=True,test=dict(metrics=dict(examples=5)))
            train.base.write_json(output/"metrics.json",metrics)
        def load(directory, *, training, team_scope):
            self.assertEqual(directory,self.directory)
            self.assertFalse(training)
            return team_scope
        with patch.object(run,"fit_group",side_effect=self.fill), \
             patch.object(data,"load_cache",side_effect=load) as loader, \
             patch.object(train,"evaluate",side_effect=evaluate) as evaluator, \
             patch.object(report,"run",return_value={}):
            run.run(self.root,self.directory,self.config,parallel=False)
            self.assertEqual(evaluator.call_count,6)
            self.assertEqual(loader.call_args_list,[
                call(self.directory,training=False,team_scope="global"),
                call(self.directory,training=False,team_scope="season")])

    def test_partial_fits_shared_initialization_drift_and_frozen_mapping_drift_are_rejected(self):
        self.fill(self.root,self.directory,self.config,"global_team")
        with self.assertRaisesRegex(ValueError,"all declared fits"):
            run.freeze(self.root,self.directory,self.config)
        self.fill(self.root,self.directory,self.config,"team_season")
        run.freeze(self.root,self.directory,self.config)
        output,_,_ = run.entries(self.root,self.config)[-1]
        saved = source.read(output/"config.json")
        changed = saved | dict(initial_components=saved["initial_components"] | dict(player_encoder="different"))
        train.base.write_json(output/"config.json",changed)
        with self.assertRaisesRegex(ValueError,"initializations differ"):
            run.freeze(self.root,self.directory,self.config)
        train.base.write_json(output/"config.json",saved)
        # Keep the altered vocabulary internally consistent within the global family:
        # the previously frozen mapping must still prevent reinterpreting model rows.
        for directory,_,scope in run.entries(self.root,self.config):
            if scope == "global":
                train.base.write_json(directory/"team_vocabulary.json",{"100":2,"200":1})
        with self.assertRaisesRegex(ValueError,"Frozen models changed"):
            run.freeze(self.root,self.directory,self.config)

    def test_report_selects_dev_despite_better_seasonal_test_and_rejects_scope_drift(self):
        for specification in run.SPECIFICATIONS:
            self.fill(self.root,self.directory,self.config,specification["experiment_name"])
        points = np.array([[110,100],[100,105],[105,101],[98,115],[106,101]],np.float32)
        outcomes = (points[:,0] > points[:,1]).astype(np.float32)
        for output,_,scope in run.entries(self.root,self.config):
            metrics = source.read(output/"metrics.json") | dict(test_evaluated=True)
            for partition in ("train","dev","test"):
                strength = (.6 if scope == "global" else .85) if partition == "test" else (
                    .8 if scope == "global" else .65)
                scores = np.where(outcomes == 1,strength,1-strength)
                metrics[partition] = dict(metrics=score_metrics(points,scores),
                    baseline=score_metrics(points,np.full(5,.6)))
                np.savez(output/f"{partition}_predictions.npz",points=points,outcome=outcomes[:,None],
                    score=scores[:,None],minutes=np.full((5,1),48,np.float32),
                    game_ids=np.array([f"{partition}-g{i}" for i in range(5)]),stint_ids=np.full(5,"whole_game"))
            train.base.write_json(output/"metrics.json",metrics)
            (output/"history.csv").write_text("epoch,outcome_bce,val_outcome_bce\n0,0.6,0.7\n")
        train.base.write_json(self.root/"matrix.json",dict(config=self.config,data_dir=str(self.directory),
            split_seed=42,split_counts=dict(train=5,dev=5,test=5),specifications=list(run.SPECIFICATIONS),
            seeds=list(run.SEEDS),expected_runs=6))
        result = report.run(self.root,repeats=30)
        self.assertEqual(result["winner"]["experiment_name"],"global_team")
        self.assertEqual(result["test_evaluated_runs"],6)
        self.assertLess(result["comparison"]["paired_test"]["outcome_bce"]["delta"],0.)
        self.assertGreater(Path(result["overview"]).stat().st_size,10000)
        output,_,_ = run.entries(self.root,self.config)[-1]
        saved = source.read(output/"config.json")
        train.base.write_json(output/"config.json",saved | dict(team_scope="global"))
        with self.assertRaisesRegex(ValueError,"provenance differs"):
            report.discover(self.root)


if __name__ == "__main__":
    unittest.main()
