"""Grid pairing, development selection, and test access discipline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_unfiltered_bce import run as sweep_module


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.settings = sweep_module.read_json(sweep_module.ROOT / "config.json")

    def test_grid_contains_all_nine_pairs_and_original_settings(self):
        grid = sweep_module.configurations(self.settings)
        self.assertEqual(len(grid), 9)
        self.assertEqual({(r["dropout"], r["l2"]) for r in grid},
                         {(d, l2) for d in (0., .1, .3) for l2 in (.0001, .001, .01)})
        self.assertEqual(grid[4], {"id": "config_05", "dropout": .1, "l2": .001})
        for row in grid:
            configs = [sweep_module.training_config(self.settings, row, seed)
                       for seed in self.settings["seeds"]]
            self.assertEqual([c["seed"] for c in configs], [42, 43, 44])
            self.assertTrue(all(c["learning_rate"] == .001 for c in configs))

    def test_grid_rejects_repeated_seed_or_parameter_pair(self):
        for name, repeated in (("seeds", [42, 42, 44]), ("dropouts", [0., .1, .1])):
            settings = copy.deepcopy(self.settings)
            settings[name] = repeated
            with self.subTest(name=name), self.assertRaises(ValueError):
                sweep_module.configurations(settings)

    def test_summary_ranks_mean_dev_and_reports_sample_standard_deviation(self):
        grid = sweep_module.configurations(self.settings)[:2]
        records = []
        for row, losses in zip(grid, ([.6, .7, .8], [.61, .62, .63])):
            for seed, loss in zip(self.settings["seeds"], losses):
                records.append(dict(configuration=row["id"], seed=seed, dev_bce=loss,
                                    dev_decisive_accuracy=.55, train_bce=.5, baseline_dev_bce=.693))
        summary = sweep_module.summarize(records, grid, self.settings["seeds"])
        self.assertEqual(summary[0]["configuration"], "config_02")
        self.assertAlmostEqual(summary[0]["dev_bce_mean"], .62)
        self.assertAlmostEqual(summary[0]["dev_bce_std"], statistics.stdev([.61, .62, .63]))
        self.assertEqual(summary[0]["runs"], 3)
        with self.assertRaises(ValueError):
            sweep_module.summarize(records[:-1], grid, self.settings["seeds"])
        with self.assertRaises(ValueError):
            sweep_module.summarize([*records, records[0]], grid, self.settings["seeds"])

    @staticmethod
    def partition(split):
        return dict(home_indices=np.zeros((3, 5), np.int64),
                    away_indices=np.ones((3, 5), np.int64),
                    target=np.array([0., .5, 1.], np.float32),
                    row_indices=np.arange(3, dtype=np.int64) + (0 if split == "train" else 3))

    def mocked_sweep(self, temporary, *, max_runs=None):
        directory, output = Path(temporary) / "data", Path(temporary) / "outputs"
        trained, evaluated = [], []

        def fake_run(data, destination, config, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "best.pt").write_bytes(f"{destination.parent.name}-{config['seed']}".encode())
            trained.append((destination.parent.name, config["seed"]))
            bce = (.60 if destination.parent.name == "config_05" else .65) + config["seed"] * .00001
            return dict(best_epoch=2, last_epoch=14, elapsed_seconds=.01,
                        train={"model": {"bce": .59}},
                        dev={"model": {"bce": bce, "decisive_accuracy": .56},
                             "constant_baseline": {"bce": .693}})

        def fake_test(data, destination):
            selection_file = output / "selection.json"
            self.assertTrue(selection_file.is_file(), "selection must be saved before opening test")
            selection = json.loads(selection_file.read_text())
            self.assertEqual(selection["selected_configuration"], "config_05")
            self.assertFalse(selection["test_evaluated_at_selection"])
            self.assertEqual(len(trained), 27, "all configurations must finish before test access")
            self.assertEqual(destination.parent.name, "config_05")
            evaluated.append((destination.parent.name, destination.name))
            return dict(checkpoint_epoch=2,
                        model={"bce": .61, "decisive_accuracy": .56, "examples": 3},
                        constant_baseline={"bce": .693})

        def fake_partition(data, split, profile_count):
            self.assertIn(split, ("train", "dev"), "sweep search must not load test")
            return self.partition(split)

        with patch.object(sweep_module, "load_profiles", return_value=(np.zeros((10, 507), np.float32), {}, {})), \
             patch.object(sweep_module, "load_partition", side_effect=fake_partition), \
             patch.object(sweep_module, "run", side_effect=fake_run), \
             patch.object(sweep_module, "evaluate_test", side_effect=fake_test):
            result = sweep_module.sweep(directory, output, self.settings, max_runs=max_runs)
        return result, trained, evaluated, output

    def test_full_sweep_freezes_dev_selection_before_only_selected_tests(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, trained, evaluated, output = self.mocked_sweep(temporary)
            self.assertEqual(len(trained), 27)
            self.assertEqual(len(set(trained)), 27)
            self.assertEqual(evaluated, [("config_05", f"seed_{seed}") for seed in (42, 43, 44)])
            self.assertEqual(result["configuration"], "config_05")
            self.assertAlmostEqual(result["test_bce_mean"], .61)
            self.assertTrue((output / "RESULTS.md").is_file())
            self.assertTrue(sweep_module.read_json(output / "progress.json")["test_evaluated"])

    def test_partial_sweep_leaves_test_unopened_and_resume_rejects_changed_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, trained, evaluated, output = self.mocked_sweep(temporary, max_runs=2)
            self.assertEqual(len(result), 2)
            self.assertEqual(len(trained), 2)
            self.assertEqual(evaluated, [])
            self.assertFalse((output / "selection.json").exists())
            self.assertFalse(sweep_module.read_json(output / "progress.json")["test_evaluated"])
            settings = copy.deepcopy(self.settings)
            settings["learning_rate"] = .003
            with self.assertRaisesRegex(ValueError, "settings differ"):
                sweep_module.sweep(Path(temporary) / "data", output, settings, resume=True)


if __name__ == "__main__":
    unittest.main()
