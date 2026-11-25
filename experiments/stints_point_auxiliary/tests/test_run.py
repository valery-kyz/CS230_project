from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_point_auxiliary import run, train, report


class RunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "outputs"
        self.data = Path(temporary.name) / "inputs"
        self.data.mkdir()
        train.base.write_json(self.data / "summary.json", dict(split_policy="random_stint_once_subset", split_manifest_id="fixed"))
        self.config = train.validate_config(dict(epochs=1))

    def populate_group(self, root, directory, config, group):
        for output, values in run.entries(root, config):
            if values["auxiliary_target"] != group:
                continue
            output.mkdir(parents=True, exist_ok=True)
            saved = values | dict(data_dir=str(directory), model_input_names=["away_ids", "context", "home_ids", "minutes"],
                uses_fixed_player_statistics=False, test_used_during_training=False, checkpoint_metric="val_outcome_bce",
                initial_weight_sha256=str(values["seed"]), initial_multitask_sha256=str(values["seed"]))
            train.base.write_json(output/"config.json", saved)
            train.base.write_json(output/"vocabulary.json", {"1": 1})
            metrics = {key: values[key] for key in ("experiment_name", "stage", "variant")}
            metrics.update(best_epoch=1, epochs_completed=1, test_evaluated=False,
                           train=dict(metrics=dict(examples=2, outcome_bce=.69)),
                           dev=dict(metrics=dict(examples=2, outcome_bce=.69)))
            train.base.write_json(output/"metrics.json", metrics)
            (output/"best.keras").write_bytes(b"frozen")
            (output/"best_multitask.keras").write_bytes(b"frozen")

    def test_all_thirty_checkpoints_freeze_before_the_one_final_test_cache(self):
        def evaluate(output, cache=None):
            self.assertEqual(len(list(self.root.glob("*/*/seed_*/metrics.json"))), 30)
            self.assertEqual(len(run.freeze_matrix(self.root, self.data, self.config)), 30)
            record = train.base.read_json(output/"metrics.json")
            record.update(test_evaluated=True, test=dict(metrics=dict(examples=2, outcome_bce=.69)))
            train.base.write_json(output/"metrics.json", record)

        with patch.object(run, "fit_group", side_effect=self.populate_group), \
             patch.object(train, "load_cache", return_value="test") as loader, \
             patch.object(train, "evaluate", side_effect=evaluate) as evaluator, \
             patch.object(report, "run", return_value=dict(run_count=30)):
            run.run(self.root, self.data, self.config, parallel=False)
            self.assertEqual(evaluator.call_count, 30)
            loader.assert_called_once_with(self.data.resolve(), training=False)
            # A completed resume does not repeat the frozen test predictions.
            def preserve(*args):
                pass
            with patch.object(run, "fit_group", side_effect=preserve):
                run.run(self.root, self.data, self.config, parallel=False)
            self.assertEqual(evaluator.call_count, 30)

    def test_incomplete_checkpoint_or_mismatched_initialization_blocks_final_tests(self):
        for group in run.GROUPS:
            self.populate_group(self.root, self.data, self.config, group)
        output, _ = run.entries(self.root, self.config)[0]
        (output/"best_multitask.keras").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            run.freeze_matrix(self.root, self.data, self.config)
        (output/"best_multitask.keras").write_bytes(b"valid")
        saved = train.base.read_json(output/"config.json")
        saved["initial_multitask_sha256"] = "different"
        train.base.write_json(output/"config.json", saved)
        with self.assertRaisesRegex(ValueError, "initial weights"):
            run.freeze_matrix(self.root, self.data, self.config)

    def test_historical_data_is_rejected_before_fitting(self):
        train.base.write_json(self.data/"summary.json", dict(split_policy="chronological"))
        with patch.object(run, "fit_group") as fitter, self.assertRaisesRegex(ValueError, "shuffled"):
            run.run(self.root, self.data)
        fitter.assert_not_called()

    def test_dev_selection_ignores_better_test_scores(self):
        groups, configs = [], {}
        for mode in run.GROUPS:
            for i in range(2 if mode != "baseline" else 1):
                name = f"{mode}_{i}"
                configs[name] = dict(auxiliary_target=mode)
                groups.append(dict(experiment_name=name, complete=True, dev_outcome_bce_mean=.68+i*.01,
                                   test_outcome_bce_mean=.70-i*.02))
        selected = report.select(groups, configs)
        self.assertTrue(all(row["experiment_name"].endswith("_0") for row in selected))


if __name__ == "__main__":
    unittest.main()
