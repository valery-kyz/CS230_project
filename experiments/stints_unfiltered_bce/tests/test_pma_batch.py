"""Batch-regime controls, checkpoint freeze order, and update-aligned diagnostics."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_unfiltered_bce import pma_batch
from experiments.stints_unfiltered_bce import pma_batch_plots


def score(bce=.689, accuracy=.55):
    return dict(bce=bce, decisive_accuracy=accuracy, examples=84060)


def fit_result(seed):
    return dict(seed=seed, best_epoch=4, last_epoch=8, best_optimizer_steps=332,
                final_optimizer_steps=664,
                train={"model": score(.687)}, dev={"model": score(.688)})


def write_json(path, value):
    Path(path).write_text(json.dumps(value))


def write_history(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PMABatchTests(unittest.TestCase):
    def setUp(self):
        self.settings = pma_batch.read_json(pma_batch.ROOT / "pma_batch_config.json")
        self.settings["workers"] = 1

    def test_agreed_model_controls_and_approximately_matched_update_budget(self):
        pma_batch.validate_settings(self.settings)
        config = pma_batch.train_config(self.settings, 42)
        self.assertEqual(config["model_config"]["pooling"], "pma")
        self.assertEqual((config["learning_rate"], config["l2"], config["dropout"]), (.001, .001, 0.))
        self.assertEqual((config["batch_size"], config["balanced_batches"], config["selection_interval"]),
                         (1024, True, 4))
        self.assertEqual(config["epochs"]*83, 33200)
        self.assertEqual(config["patience"]*config["selection_interval"]*83, 3984)
        for name, value in (("balanced_batches", False), ("epochs", 100),
                            ("selection_interval", 1), ("workers", True)):
            changed = copy.deepcopy(self.settings)
            changed[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                pma_batch.validate_settings(changed)

    def test_freeze_requires_three_distinct_seeds_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            rows = [fit_result(seed) for seed in self.settings["seeds"]]
            for seed in self.settings["seeds"]:
                directory = output / f"seed_{seed}"
                directory.mkdir()
                (directory / "best.pt").write_bytes(str(seed).encode())
            for incomplete in (rows[:-1], [rows[0], rows[0], rows[-1]]):
                with self.assertRaisesRegex(ValueError, "All three"):
                    pma_batch.freeze_models(output, self.settings, incomplete)
            frozen = pma_batch.freeze_models(output, self.settings, rows)
            self.assertEqual(len(frozen["checkpoint_sha256"]), 3)
            self.assertFalse(frozen["test_evaluated_at_freeze"])
            self.assertEqual(pma_batch.freeze_models(output, self.settings, rows), frozen)
            (output / "seed_43/best.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen"):
                pma_batch.freeze_models(output, self.settings, rows)

    def execute_mocked(self, root, *, bad_reference=False):
        output, reference = (root / "output").resolve(), (root / "reference").resolve()
        events, trained = [], []

        def train(data_dir, destination, settings, seed, resume):
            self.assertEqual(destination, output)
            new_dir, old_dir = output / f"seed_{seed}", reference / f"seed_{seed}"
            new_dir.mkdir(parents=True)
            old_dir.mkdir(parents=True)
            config = pma_batch.train_config(settings, seed)
            hashes = {"train.npz": str(seed)}
            write_json(new_dir / "config.json", dict(training=config, input_sha256=hashes))
            old_config = dict(config, batch_size=256, balanced_batches=False, selection_interval=1, epochs=100)
            write_json(old_dir / "config.json", dict(training=old_config,
                input_sha256={"train.npz": "wrong"} if bad_reference else hashes))
            result = fit_result(seed)
            write_json(new_dir / "metrics.json", result)
            write_json(old_dir / "metrics.json", dict(best_epoch=1, last_epoch=2,
                train={"model": score(.6872)}, dev={"model": score(.6882)}))
            (new_dir / "best.pt").write_bytes(f"PMA-{seed}".encode())
            old_test = dict(input_sha256=dict(hashes, **{"test.npz": str(seed)}), model=score(.689, .55))
            write_json(old_dir / "test_metrics.json", old_test)
            write_history(old_dir / "history.csv", [dict(epoch=i, train_bce=.693-.001*i,
                dev_bce=.694-.001*i) for i in range(3)])
            write_history(new_dir / "history.csv", [dict(epoch=i, optimizer_steps=i*83,
                train_bce=.693-.00025*i, dev_bce=.694-.00025*i) for i in range(9)])
            trained.append(seed)
            events.append("fit")
            return result

        def evaluate(data, destination, **kwargs):
            self.assertEqual(set(trained), {42, 43, 44})
            frozen = pma_batch.read_json(output / "frozen_models.json")
            self.assertEqual(len(frozen["checkpoint_sha256"]), 3)
            self.assertFalse(frozen["test_evaluated_at_freeze"])
            self.assertIs(kwargs["model_class"], pma_batch.StintAttention)
            seed = int(destination.name.removeprefix("seed_"))
            measured = dict(input_sha256={"train.npz": str(seed), "test.npz": str(seed)},
                            model=score(.6888, .551))
            write_json(destination / "test_metrics.json", measured)
            events.append("test")
            return measured

        with patch.object(pma_batch, "train_one", side_effect=train), \
             patch.object(pma_batch, "evaluate_test", side_effect=evaluate):
            result = pma_batch.run_experiment(root / "data", output, self.settings, reference_dir=reference)
        return result, events, output, reference

    def test_all_three_fits_freeze_before_test_and_matched_report_is_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, events, output, _ = self.execute_mocked(Path(temporary))
            self.assertEqual(events, ["fit"]*3 + ["test"]*3)
            self.assertEqual(len(result["runs"]), 3)
            self.assertTrue((output / "RESULTS.md").is_file())
            self.assertTrue(pma_batch.read_json(output / "progress.json")["test_evaluated"])
            for paired in result["paired_1024_minus_256"]:
                self.assertAlmostEqual(paired["test_bce_difference"], -.0002)
                self.assertAlmostEqual(paired["test_accuracy_difference"], .001)

    def test_changed_settings_and_mismatched_reference_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, output, reference = self.execute_mocked(root)
            changed = copy.deepcopy(self.settings)
            changed["learning_rate"] = .002
            with patch.object(pma_batch, "train_one") as train:
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    pma_batch.run_experiment(root / "data", output, changed, resume=True, reference_dir=reference)
                train.assert_not_called()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "data or saved partitions differ"):
                self.execute_mocked(Path(temporary), bad_reference=True)

    def test_jitter_uses_common_optimizer_grid_not_native_epoch_density(self):
        interval = 329
        old = [dict(epoch=i, train_bce=1-.01*i, dev_bce=2-.01*i) for i in range(10)]
        new = [dict(epoch=i, optimizer_steps=i*83, train_bce=1-.01*i*83/interval,
                    dev_bce=2-.01*i*83/interval) for i in range(37)]
        result = pma_batch.jitter_comparison(old, new, interval)
        self.assertEqual(result["common_update_window_start"], 658)
        self.assertEqual(result["interval_updates"], interval)
        for split in ("train", "dev"):
            self.assertAlmostEqual(result[f"batch256_{split}_change_rms"], .01)
            self.assertAlmostEqual(result[f"batch1024_{split}_change_rms"], .01)
            self.assertAlmostEqual(result[f"batch256_{split}_change_std"], 0.)
            self.assertAlmostEqual(result[f"batch1024_{split}_change_std"], 0.)

    def test_plot_loader_derives_old_steps_and_rejects_data_mismatch(self):
        self.assertEqual(pma_batch_plots.history_steps([dict(epoch=i) for i in range(3)], 329).tolist(),
                         [0, 329, 658])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertIsNone(pma_batch_plots.load_runs(root / "missing", root / "reference"))
            _, _, output, reference = self.execute_mocked(root)
            runs = pma_batch_plots.load_runs(output, reference)
            self.assertEqual(set(runs), {42, 43, 44})
            config_path = output / "seed_42/config.json"
            config = pma_batch.read_json(config_path)
            config["input_sha256"]["train.npz"] = "wrong"
            write_json(config_path, config)
            with self.assertRaisesRegex(ValueError, "matching prepared data"):
                pma_batch_plots.load_runs(output, reference)


if __name__ == "__main__":
    unittest.main()
