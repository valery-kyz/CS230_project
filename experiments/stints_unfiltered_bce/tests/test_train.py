"""Soft-label metrics, partition isolation, and a tiny end-to-end training run."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train


def partition(target, rows):
    """Ten fixed players per example, with both home and away ordering varied."""
    n = len(target)
    return dict(home_indices=np.tile(np.arange(5, dtype=np.int64), (n, 1)),
                away_indices=np.tile(np.arange(5, 10, dtype=np.int64), (n, 1)),
                target=np.asarray(target, dtype=np.float32), row_indices=np.asarray(rows, dtype=np.int64))


class MetricsTests(unittest.TestCase):
    def test_stable_bce_includes_ties_but_accuracy_excludes_them(self):
        logits = np.array([1000., -1000., 0., 1000., -1000.])
        target = np.array([1., 0., .5, .5, .5])
        result = train.metrics(logits, target)
        self.assertAlmostEqual(result["bce"], (1000 + np.log(2.)) / 5)
        self.assertEqual(result["examples"], 5)
        self.assertEqual(result["ties"], 3)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["decisive_examples"], 2)
        self.assertEqual(result["decisive_accuracy"], 1.)
        self.assertAlmostEqual(result["tie_mean_prediction"], .5)
        self.assertAlmostEqual(result["tie_bce"], (1000 + np.log(2.)) / 3)
        self.assertAlmostEqual(result["bce"], torch.nn.functional.binary_cross_entropy_with_logits(
            torch.from_numpy(logits), torch.from_numpy(target)).item())

    def test_all_ties_or_no_ties_produce_explicit_missing_metrics(self):
        ties = train.metrics(np.array([-1., 1.]), np.array([.5, .5]))
        self.assertIsNone(ties["decisive_accuracy"])
        self.assertEqual(ties["decisive_examples"], 0)
        self.assertAlmostEqual(ties["tie_mean_prediction"], .5)
        decisive = train.metrics(np.array([-1., 1.]), np.array([0., 1.]))
        self.assertIsNone(decisive["tie_mean_prediction"])
        self.assertIsNone(decisive["tie_bce"])
        self.assertEqual(decisive["decisive_accuracy"], 1.)

    def test_invalid_metrics_are_rejected(self):
        for logits, target in (([], []), ([0.], [.25]), ([np.inf], [1.]), ([0., 1.], [1.])):
            with self.subTest(logits=logits, target=target), self.assertRaises(ValueError):
                train.metrics(logits, target)


class PartitionTests(unittest.TestCase):
    def test_valid_ties_and_short_stints_need_no_duration_or_context_field(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = partition([0., .5, 1.], [3, 4, 5])
            np.savez_compressed(Path(temporary) / "train.npz", **data)
            loaded = train.load_partition(temporary, "train", 10)
            for key in data:
                np.testing.assert_array_equal(loaded[key], data[key])

    def test_bad_indices_targets_and_duplicate_source_rows_are_rejected(self):
        cases = {
            "invalid_target": ("target", np.array([0., .25, 1.], np.float32)),
            "duplicate_row": ("row_indices", np.array([0, 0, 2], np.int64)),
            "negative_row": ("row_indices", np.array([-1, 1, 2], np.int64)),
            "wrong_index_dtype": ("home_indices", np.zeros((3, 5), np.float32)),
            "negative_profile": ("away_indices", np.full((3, 5), -1, np.int64)),
            "outside_profile_table": ("away_indices", np.full((3, 5), 10, np.int64)),
        }
        with tempfile.TemporaryDirectory() as temporary:
            for name, (key, value) in cases.items():
                with self.subTest(case=name):
                    data = partition([0., .5, 1.], [0, 1, 2])
                    data[key] = value
                    np.savez_compressed(Path(temporary) / "train.npz", **data)
                    with self.assertRaises(ValueError):
                        train.load_partition(temporary, "train", 10)
            data = partition([0., .5, 1.], [0, 1, 2])
            data["context"] = np.zeros((3, 2), np.float32)
            np.savez_compressed(Path(temporary) / "train.npz", **data)
            with self.assertRaises(ValueError):
                train.load_partition(temporary, "train", 10)

    def test_partition_disjointness_uses_stint_rows_not_game_ids(self):
        first = partition([0., .5], [0, 1])
        second = partition([1.], [2])
        train.ensure_disjoint(first, second)
        overlapping = partition([1.], [1])
        with self.assertRaisesRegex(ValueError, "multiple partitions"):
            train.ensure_disjoint(first, overlapping)


class TrainingIntegrationTests(unittest.TestCase):
    def test_one_epoch_training_resume_and_delayed_test_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "run"
            data.mkdir()
            names = [f"feature_{i}" for i in range(507)]
            rng = np.random.default_rng(42)
            np.save(data / "profiles.npy", rng.normal(size=(10, 507)).astype(np.float32), allow_pickle=False)
            (data / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
            (data / "preprocessing.json").write_text(json.dumps(dict(
                feature_names=names, clip_percentiles=[3., 97.])))
            np.savez_compressed(data / "train.npz", **partition([0., .5, 1., 1., .5, 0.], range(6)))
            np.savez_compressed(data / "dev.npz", **partition([0., .5, 1.], range(6, 9)))
            config = dict(epochs=1, batch_size=3, patience=12, threads=1, learning_rate=.001,
                          l2=.001, min_delta=.0001, dropout=.1, device="cpu", seed=42,
                          model_config=dict(feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
                                            head_hidden_dims=[64, 32]))

            # No test archive exists: completing training proves it was not opened.
            result = train.run(data, output, config)
            self.assertFalse(result["test_evaluated"])
            self.assertEqual(result["last_epoch"], 1)
            self.assertEqual(result["train"]["model"]["ties"], 2)
            self.assertEqual(result["dev"]["model"]["ties"], 1)
            self.assertFalse((output / "test_metrics.json").exists())
            self.assertTrue((output / "loss.png").exists())
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["training"], config)
            self.assertEqual(saved["preprocessing"]["clip_percentiles"], [3., 97.])
            self.assertEqual(saved["model_config"]["feature_count"], 507)
            self.assertNotIn("test.npz", saved["input_sha256"])
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([int(row["epoch"]) for row in history], [0, 1])
            self.assertEqual(result["best_epoch"], min(range(2), key=lambda i: float(history[i]["dev_bce"])))
            np.testing.assert_allclose(result["dev"]["model"]["bce"],
                                       float(history[result["best_epoch"]]["dev_bce"]))

            # A completed run is reused only with matching settings and input hashes.
            self.assertEqual(train.run(data, output, config, resume=True), result)
            changed = dict(config, dropout=.3)
            with self.assertRaisesRegex(ValueError, "differs"):
                train.run(data, output, changed, resume=True)

            np.savez_compressed(data / "test.npz", **partition([.5, 1., 0.], range(9, 12)))
            evaluated = train.evaluate_test(data, output)
            self.assertEqual(evaluated["model"]["examples"], 3)
            self.assertEqual(evaluated["model"]["ties"], 1)
            self.assertEqual(evaluated["model"]["decisive_examples"], 2)
            self.assertTrue((output / "test_metrics.json").exists())
            with np.load(output / "test_predictions.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["row_indices"], [9, 10, 11])
                np.testing.assert_array_equal(archive["target"], [.5, 1., 0.])
                self.assertTrue(np.isfinite(archive["expected_outcome"]).all())


if __name__ == "__main__":
    unittest.main()
