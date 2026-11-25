"""Exact row coverage, optional checkpoint cadence, and optimization diagnostics."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train
from experiments.stints_unfiltered_bce.network import StintMLP


def configuration(**changes):
    result = dict(epochs=3, batch_size=8, patience=12, threads=1, learning_rate=.001,
                  l2=.001, min_delta=.0001, dropout=0., device="cpu", seed=42,
                  model_config=dict(feature_count=507, encoder_hidden_dim=64,
                                    embedding_dim=32, head_hidden_dims=[64, 32]))
    return dict(result, **changes)


def prepared_directory(path):
    path.mkdir()
    names = [f"feature_{i}" for i in range(507)]
    profiles = np.random.default_rng(42).normal(size=(10, 507)).astype(np.float32)
    np.save(path / "profiles.npy", profiles)
    (path / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
    (path / "preprocessing.json").write_text(json.dumps(dict(feature_names=names, clip_percentiles=[3., 97.])))
    for name, count, start in (("train", 17, 0), ("dev", 4, 17)):
        np.savez_compressed(path / f"{name}.npz",
            home_indices=np.tile(np.arange(5, dtype=np.int64), (count, 1)),
            away_indices=np.tile(np.arange(5, 10, dtype=np.int64), (count, 1)),
            target=np.resize(np.array([0., .5, 1.], np.float32), count),
            row_indices=np.arange(start, start + count, dtype=np.int64))
    return profiles


class MinibatchTests(unittest.TestCase):
    def test_default_chunks_preserve_original_small_last_batch(self):
        order = torch.randperm(84060, generator=torch.Generator().manual_seed(42))
        batches = train.minibatches(order, 256)
        self.assertEqual(len(batches), 329)
        self.assertEqual([len(batch) for batch in batches[:-1]], [256] * 328)
        self.assertEqual(len(batches[-1]), 92)
        torch.testing.assert_close(torch.cat(batches), order, rtol=0, atol=0)

    def test_balanced_1024_retains_every_shuffled_row_exactly_once(self):
        order = torch.randperm(84060, generator=torch.Generator().manual_seed(42))
        batches = train.minibatches(order, 1024, balanced=True)
        sizes = [len(batch) for batch in batches]
        self.assertEqual(len(batches), 83)
        self.assertEqual(set(sizes), {1012, 1013})
        self.assertEqual(sizes.count(1013), 64)
        self.assertEqual(sizes.count(1012), 19)
        torch.testing.assert_close(torch.cat(batches), order, rtol=0, atol=0)
        torch.testing.assert_close(torch.sort(torch.cat(batches)).values, torch.arange(84060), rtol=0, atol=0)
        repeated = train.minibatches(torch.randperm(84060, generator=torch.Generator().manual_seed(42)),
                                     1024, balanced=True)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(batches, repeated)))

    def test_small_numpy_batches_and_invalid_arguments(self):
        order = np.array([3, 0, 2, 1], dtype=np.int64)
        self.assertEqual(len(train.minibatches(order, 1024, balanced=True)), 1)
        np.testing.assert_array_equal(train.minibatches(order, 1024, balanced=True)[0], order)
        for value, size, balanced in ((order, 0, True), (order, True, True), (order, 2, 1),
                                       (np.array([], np.int64), 2, True), (order.reshape(2, 2), 2, False)):
            with self.subTest(size=size, balanced=balanced), self.assertRaises(ValueError):
                train.minibatches(value, size, balanced)

    def test_optional_config_flags_are_validated(self):
        train.validate_config(configuration())
        train.validate_config(configuration(balanced_batches=True, selection_interval=4))
        for changes in (dict(balanced_batches=1), dict(balanced_batches="true"),
                        dict(selection_interval=0), dict(selection_interval=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                train.validate_config(configuration(**changes))


class BalancedTrainingTests(unittest.TestCase):
    def test_diagnostics_step_counts_and_final_checkpoint_eligibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "run"
            prepared_directory(data)
            config = configuration(balanced_batches=True, selection_interval=2)
            result = train.run(data, output, config)
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([int(row["optimizer_steps"]) for row in history], [0, 3, 6, 9])
            self.assertEqual([row["checkpoint_eligible"] for row in history], ["True", "False", "True", "True"])
            self.assertEqual(result["final_optimizer_steps"], 9)
            self.assertEqual(result["best_optimizer_steps"], 3 * result["best_epoch"])
            for row in history:
                self.assertGreater(float(row["train_l2_penalty"]), 0.)
                self.assertAlmostEqual(float(row["train_objective"]),
                    float(row["train_bce"]) + float(row["train_l2_penalty"]))
                for split in ("train", "dev"):
                    self.assertGreaterEqual(float(row[f"{split}_logit_std"]), 0.)
                    self.assertTrue(0 < float(row[f"{split}_mean_prediction"]) < 1)
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            model = StintMLP(**saved["model_config"])
            model.load_state_dict(saved["state_dict"])
            penalty = float(.5 * config["l2"] * sum(p.detach().square().sum()
                                                    for p in model.parameters() if p.ndim >= 2))
            self.assertAlmostEqual(penalty, float(history[result["best_epoch"]]["train_l2_penalty"]))
            self.assertEqual(saved["optimizer_steps"], result["best_optimizer_steps"])
            self.assertFalse((data / "test.npz").exists())
            metadata = train.read_json(output / "config.json")
            self.assertEqual(metadata["checkpoint_selection_interval"], 2)
            self.assertEqual(metadata["checkpoint_metric"], "dev_bce")

    def test_off_cadence_improvement_cannot_select_or_reset_patience(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "run"
            prepared_directory(data)
            config = configuration(epochs=6, patience=1, balanced_batches=True, selection_interval=2)
            actual_metrics = train.metrics
            dev_values = [.7, .6, .65, .1, .66]
            calls = 0

            def controlled_metrics(logits, target):
                nonlocal calls
                score = actual_metrics(logits, target)
                if calls < 2 * len(dev_values) and calls % 2:
                    score["bce"] = dev_values[calls // 2]
                calls += 1
                return score

            with patch.object(train, "metrics", side_effect=controlled_metrics):
                result = train.run(data, output, config)
            self.assertEqual(result["best_epoch"], 2)
            self.assertEqual(result["last_epoch"], 4)
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual(float(history[3]["dev_bce"]), .1)
            self.assertEqual(history[3]["checkpoint_eligible"], "False")
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
