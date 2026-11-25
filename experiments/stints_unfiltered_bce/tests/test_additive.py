"""Additive experiment controls, matched predictions, and evaluation discipline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce import additive


class AdditiveExperimentTests(unittest.TestCase):
    def setUp(self):
        self.settings = additive.read_json(additive.ROOT / "additive_config.json")
        self.settings["workers"] = 1

    @staticmethod
    def score():
        return additive.prediction_metrics(np.array([1., 0., -1.]), np.array([1., .5, 0.]))

    def record(self, seed):
        score = self.score()
        return dict(seed=seed, best_epoch=2, last_epoch=14,
                    train={"model": score}, dev={"model": score})

    def test_training_controls_keep_the_feature_based_additive_comparison_matched(self):
        additive.validate_settings(self.settings)
        config = additive.training_config(self.settings, 42)
        self.assertEqual(config["model_config"], dict(feature_count=507, encoder_hidden_dim=64, embedding_dim=32))
        self.assertEqual((config["learning_rate"], config["l2"], config["dropout"]), (.001, .001, 0.))
        self.assertEqual((config["batch_size"], config["epochs"], config["patience"]), (256, 100, 12))
        self.assertFalse(config["balanced_batches"])
        self.assertEqual(config["selection_interval"], 1)
        for changed in (dict(self.settings, seeds=[42, 42, 44]), dict(self.settings, workers=True)):
            with self.assertRaises(ValueError):
                additive.validate_settings(changed)
        changed = copy.deepcopy(self.settings)
        changed["model_config"]["embedding_dim"] = 16
        with self.assertRaisesRegex(ValueError, "agreed"):
            additive.validate_settings(changed)

    def test_soft_target_mse_uses_probabilities_and_includes_ties(self):
        logits = np.array([np.log(3.), -np.log(3.), 0.])
        target = np.array([1., 0., .5])
        result = additive.prediction_metrics(logits, target)
        self.assertAlmostEqual(result["soft_target_mse"], (.25**2 + .25**2)/3)
        self.assertEqual(result["decisive_accuracy"], 1.)
        self.assertEqual(result["examples"], 3)
        self.assertEqual(result["ties"], 1)
        extreme = additive.prediction_metrics(np.array([1000., -1000., 1000.]), np.array([1., 0., .5]))
        self.assertAlmostEqual(extreme["soft_target_mse"], .25/3)
        self.assertTrue(np.isfinite(extreme["bce"]))
        with self.assertRaises(ValueError):
            additive.prediction_metrics([0.], [.25])

    def test_freeze_requires_all_distinct_seeds_and_detects_mutated_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            records = [self.record(seed) for seed in self.settings["seeds"]]
            for seed in self.settings["seeds"]:
                directory = output / f"seed_{seed}"
                directory.mkdir()
                (directory / "best.pt").write_bytes(str(seed).encode())
            for incomplete in (records[:-1], [records[0], records[0], records[-1]]):
                with self.assertRaisesRegex(ValueError, "Every additive fit"):
                    additive.freeze_models(output, self.settings, incomplete)
            frozen = additive.freeze_models(output, self.settings, records)
            self.assertFalse(frozen["test_evaluated_at_freeze"])
            self.assertEqual(set(frozen["checkpoint_sha256"]), {"42", "43", "44"})
            self.assertEqual(additive.freeze_models(output, self.settings, records), frozen)
            (output / "seed_42/best.pt").write_bytes(b"mutated")
            with self.assertRaisesRegex(ValueError, "Frozen additive"):
                additive.freeze_models(output, self.settings, records)

    def test_all_three_fits_finish_and_freeze_before_any_test_is_evaluated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            events = []

            def fit(data, destination, settings, seed, resume):
                directory = destination / f"seed_{seed}"
                directory.mkdir()
                (directory / "best.pt").write_bytes(str(seed).encode())
                events.append(("fit", seed))
                return self.record(seed)

            def evaluate(data, directory, **kwargs):
                seed = int(directory.name.removeprefix("seed_"))
                frozen = additive.read_json(output / "frozen_models.json")
                self.assertEqual(events[:3], [("fit", seed) for seed in (42, 43, 44)])
                self.assertEqual(len(frozen["checkpoint_sha256"]), 3)
                self.assertFalse(frozen["test_evaluated_at_freeze"])
                self.assertIs(kwargs["model_class"], additive.StintAdditive)
                events.append(("test", seed))
                return dict(model=self.score(), input_sha256={"test.npz": str(seed)})

            def compare(destination, records, tests, reference):
                self.assertEqual([r["seed"] for r in records], [42, 43, 44])
                self.assertEqual([r["seed"] for r in tests], [42, 43, 44])
                return dict(comparison=[dict(model="Additive player-score MLP", parameter_count=34625,
                    **additive.aggregate([self.score()]*3))], runs=records)

            with patch.object(additive, "train_one", side_effect=fit), \
                 patch.object(additive, "evaluate_test", side_effect=evaluate), \
                 patch.object(additive, "build_comparison", side_effect=compare):
                result = additive.run_experiment(root / "data", output, self.settings, reference_dir=root / "reference")
            self.assertEqual(events, [("fit", s) for s in (42, 43, 44)] + [("test", s) for s in (42, 43, 44)])
            self.assertEqual(len(result["runs"]), 3)
            self.assertTrue(additive.read_json(output / "progress.json")["test_evaluated"])

    def make_comparison_fixture(self, root):
        output, reference = root / "additive", root / "reference"
        output.mkdir()
        reference.mkdir()
        additive.write_json(output / "config.json", self.settings)
        additive.write_json(reference / "test_summary.json", dict(configuration="config_02"))
        bases = [reference / "linear_baseline", output, reference / "config_02",
                 reference / "attention_pooling/mean", reference / "attention_pooling/pma",
                 reference / "pma_batch_1024"]
        tests = []
        for index, base in enumerate(bases):
            for seed in (42, 43, 44):
                directory = base / f"seed_{seed}"
                directory.mkdir(parents=True)
                value = .5 + .1*index + .02*(seed-42)
                logits = np.array([value, 0., -value])
                target = np.array([1., .5, 0.], np.float32)
                rows = np.arange(3, dtype=np.int64) + 100*seed
                np.savez_compressed(directory / "test_predictions.npz", row_indices=rows, target=target, logit=logits)
                measured = dict(model=additive.prediction_metrics(logits, target),
                                input_sha256={"train.npz": str(seed), "test.npz": f"test-{seed}"})
                additive.write_json(directory / "test_metrics.json", measured)
                if base == output:
                    tests.append(dict(seed=seed, metrics=measured))
                    torch.save(dict(train_prior=.5), directory / "best.pt")
        return output, reference, [self.record(s) for s in (42, 43, 44)], tests

    def test_matched_comparison_recomputes_metrics_and_rejects_different_rows_labels_or_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, reference, records, tests = self.make_comparison_fixture(Path(temporary))
            result = additive.build_comparison(output, records, tests, reference)
            self.assertEqual(len(result["comparison"]), 7)
            self.assertEqual(len(result["paired_against_additive"]), 15)
            scores = []
            for seed in (42, 43, 44):
                with np.load(output / f"seed_{seed}/test_predictions.npz") as archive:
                    p = np.exp(-np.logaddexp(0., -archive["logit"]))
                    scores.append(float(np.square(p-archive["target"]).mean()))
            row = next(r for r in result["comparison"] if r["model"] == "Additive player-score MLP")
            self.assertAlmostEqual(row["test_soft_target_mse_mean"], float(np.mean(scores)))
            self.assertAlmostEqual(row["test_soft_target_mse_std"], float(np.std(scores, ddof=1)))
            self.assertTrue((output / "RESULTS.md").is_file())
            destination = reference / "linear_baseline/seed_42"
            with np.load(destination / "test_predictions.npz") as archive:
                original = {k: archive[k].copy() for k in archive.files}
            for key in ("row_indices", "target"):
                changed = {k: v.copy() for k, v in original.items()}
                changed[key][0] = changed[key][0] + 1 if key == "row_indices" else .5
                np.savez_compressed(destination / "test_predictions.npz", **changed)
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    additive.build_comparison(output, records, tests, reference)
            np.savez_compressed(destination / "test_predictions.npz", **original)
            metadata = additive.read_json(destination / "test_metrics.json")
            metadata["input_sha256"]["test.npz"] = "different"
            additive.write_json(destination / "test_metrics.json", metadata)
            with self.assertRaisesRegex(ValueError, "identical prepared data/splits"):
                additive.build_comparison(output, records, tests, reference)

    def test_changed_resume_settings_are_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            changed = dict(self.settings, learning_rate=.002)
            additive.write_json(output / "config.json", changed)
            with patch.object(additive, "train_one") as train:
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    additive.run_experiment(root / "data", output, self.settings, resume=True)
                train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
