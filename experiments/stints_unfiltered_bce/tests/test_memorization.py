"""Distinct-input sampling, soft-label pass gates, and train-only capacity artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.stints_unfiltered_bce import memorization
from experiments.stints_unfiltered_bce.network import StintMLP


def settings(**changes):
    return dict(memorization.read_json(memorization.ROOT / "memorization_config.json"), **changes)


def distinct_partition(count):
    blocks = np.arange(count * 10, dtype=np.int64).reshape(count, 10)
    return dict(home_indices=blocks[:, :5], away_indices=blocks[:, 5:],
                target=np.resize(np.array([0., .5, 1.], np.float32), count),
                row_indices=np.arange(100, 100 + count, dtype=np.int64))


class SelectionTests(unittest.TestCase):
    def test_actual_input_dedup_ignores_ids_order_and_reversed_matchups(self):
        rng = np.random.default_rng(3)
        profiles = rng.normal(size=(30, 507)).astype(np.float32)
        profiles[20:30] = profiles[:10]  # Different IDs, identical normalized vectors.
        train = dict(
            home_indices=np.array([[0, 1, 2, 3, 4], [4, 2, 0, 3, 1], [5, 6, 7, 8, 9],
                                   [20, 21, 22, 23, 24], [0, 1, 2, 3, 4], [15, 16, 17, 18, 19]], np.int64),
            away_indices=np.array([[5, 6, 7, 8, 9], [8, 6, 9, 5, 7], [0, 1, 2, 3, 4],
                                   [25, 26, 27, 28, 29], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]], np.int64),
            target=np.array([0., 1., .5, .5, 1., 0.], np.float32),
            row_indices=np.arange(100, 106, dtype=np.int64))
        self.assertEqual(memorization.team_fingerprint(profiles, train["home_indices"][0]),
                         memorization.team_fingerprint(profiles, train["home_indices"][3]))
        subset, selection = memorization.select_examples(profiles, train, count=2, seed=42)
        self.assertEqual(selection["training_positions"], [3, 4])
        self.assertEqual(selection["duplicate_or_reverse_matchups_skipped"], 1)
        self.assertEqual(selection["identical_home_away_inputs_skipped"], 1)
        np.testing.assert_array_equal(subset["target"], [.5, 1.])
        with self.assertRaisesRegex(ValueError, "Only 2 distinct"):
            memorization.select_examples(profiles, train, count=3, seed=42)

    def test_sampling_is_reproducible_and_independent_of_outcomes(self):
        profiles = np.random.default_rng(7).normal(size=(100, 507)).astype(np.float32)
        train = distinct_partition(10)
        first, selection = memorization.select_examples(profiles, train, 5, 42)
        repeated, repeated_selection = memorization.select_examples(profiles, train, 5, 42)
        self.assertEqual(selection, repeated_selection)
        np.testing.assert_array_equal(first["row_indices"], repeated["row_indices"])
        changed = dict(train, target=1. - train["target"])
        _, changed_selection = memorization.select_examples(profiles, changed, 5, 42)
        self.assertEqual(selection, changed_selection)
        _, other = memorization.select_examples(profiles, train, 5, 43)
        self.assertNotEqual(selection["training_positions"], other["training_positions"])
        self.assertTrue(set(first["row_indices"]) <= set(train["row_indices"]))


class PassCriteriaTests(unittest.TestCase):
    def test_ties_have_nonzero_infimum_and_near_ideal_predictions_pass(self):
        score = memorization.measure(np.array([100., -100., 0.]), np.array([1., 0., .5]), settings())
        self.assertAlmostEqual(score["theoretical_bce_infimum"], math.log(2.) / 3)
        self.assertAlmostEqual(score["bce"], math.log(2.) / 3)
        self.assertAlmostEqual(score["bce_excess"], 0.)
        self.assertEqual(score["decisive_accuracy"], 1.)
        self.assertEqual(score["max_tie_probability_error"], 0.)
        self.assertTrue(score["passed"])

    def test_maximum_error_and_bce_excess_are_both_required(self):
        # A single miscalibrated tie barely changes mean BCE but fails the max-error gate.
        probability = np.full(64, .5)
        probability[0] = .525
        logits = np.log(probability / (1. - probability))
        outlier = memorization.measure(logits, np.full(64, .5), settings())
        self.assertLess(outlier["bce_excess"], .001)
        self.assertGreater(outlier["max_probability_error"], .02)
        self.assertFalse(outlier["passed"])
        # Correct and confident decisions can still exceed the stricter mean-loss tolerance.
        probability = np.array([.995, .005, .5])
        logits = np.log(probability / (1. - probability))
        not_precise_enough = memorization.measure(logits, np.array([1., 0., .5]), settings())
        self.assertEqual(not_precise_enough["decisive_accuracy"], 1.)
        self.assertLess(not_precise_enough["max_probability_error"], .02)
        self.assertGreater(not_precise_enough["bce_excess"], .001)
        self.assertFalse(not_precise_enough["passed"])

    def test_diagnostic_rejects_regularization(self):
        for changed in ({"dropout": .1}, {"l2": .001}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "dropout=0 and L2=0"):
                memorization.validate_config(settings(**changed))


class MemorizationIntegrationTests(unittest.TestCase):
    def test_training_only_artifacts_and_restored_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "data/seed_42"
            directory.mkdir(parents=True)
            names = [f"feature_{i}" for i in range(507)]
            profiles = np.random.default_rng(8).normal(size=(90, 507)).astype(np.float32)
            np.save(directory / "profiles.npy", profiles)
            (directory / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
            (directory / "preprocessing.json").write_text(json.dumps(dict(feature_names=names, clip_percentiles=[3., 97.])))
            train = distinct_partition(9)
            np.savez_compressed(directory / "train.npz", **train)
            # No dev/test files exist: successful execution proves train-only operation.
            config = settings(sample_size=9, initialization_seeds=[42], max_updates=2,
                              evaluate_every=1, threads=1)
            output = root / "outputs"
            summary = memorization.run_diagnostic(root / "data", output, config)
            self.assertFalse(summary["dev_used"])
            self.assertFalse(summary["test_used"])
            self.assertEqual(summary["runs"][0]["parameter_count"], 44962)
            self.assertEqual(set(summary["sample_selection"]["source_row_indices"]), set(train["row_indices"]))
            self.assertEqual(set(summary["sample_selection"]["input_sha256"]),
                             {"profiles.npy", "feature_manifest.json", "preprocessing.json", "train.npz"})
            saved = torch.load(output / "seed_42/best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["model_config"]["dropout"], 0.)
            model = StintMLP(**saved["model_config"])
            model.load_state_dict(saved["state_dict"])
            model.eval()
            with np.load(output / "sample.npz") as sample, np.load(output / "seed_42/predictions.npz") as pred:
                home = torch.from_numpy(profiles[sample["home_indices"]])
                away = torch.from_numpy(profiles[sample["away_indices"]])
                with torch.no_grad():
                    actual_logits = model(home, away).numpy()
                np.testing.assert_array_equal(actual_logits, pred["logit"])
                np.testing.assert_array_equal(sample["target"], pred["target"])
                self.assertEqual(memorization.measure(pred["logit"], pred["target"], config),
                                 summary["runs"][0]["final"])
            self.assertTrue((output / "RESULTS.md").exists())
            with self.assertRaisesRegex(ValueError, "fresh memorization output"):
                memorization.run_diagnostic(root / "data", output, config)


if __name__ == "__main__":
    unittest.main()
