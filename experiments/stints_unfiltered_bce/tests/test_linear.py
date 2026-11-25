"""Linear-baseline representation, convex fit, and evaluation discipline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import linear
from experiments.stints_unfiltered_bce.linear_model import StintLinear
from experiments.stints_unfiltered_bce.train import metrics


def settings():
    config = linear.read_json(linear.ROOT / "linear_config.json")
    return dict(config, max_iterations=150, threads=1, pool_batch_size=2)


def partition(labels, first_row=0):
    n = len(labels)
    home = np.tile(np.arange(5, dtype=np.int64), (n, 1))
    away = np.tile(np.arange(5, 10, dtype=np.int64), (n, 1))
    home[1::2], away[1::2] = away[1::2].copy(), home[1::2].copy()
    return dict(home_indices=home, away_indices=away,
                target=np.asarray(labels, np.float32),
                row_indices=np.arange(first_row, first_row+n, dtype=np.int64))


class LinearRepresentationTests(unittest.TestCase):
    def test_chunked_pooling_matches_network_in_float64(self):
        rng = np.random.default_rng(8)
        profiles = rng.normal(size=(10, 507)).astype(np.float32)
        data = partition([0., .5, 1., 0., 1.])
        model = StintLinear().double()
        with torch.no_grad():
            model.weight.copy_(torch.linspace(-.02, .02, 507))
            model.home_bias.fill_(.15)
        raw = torch.from_numpy(profiles.astype(np.float64))
        direct = model(raw[data["home_indices"]], raw[data["away_indices"]])
        pooled = linear.pooled_difference(profiles, data, batch_size=2)
        self.assertEqual(pooled.dtype, torch.float64)
        torch.testing.assert_close(model.logits_from_difference(pooled), direct)
        torch.testing.assert_close(linear.pooled_difference(profiles, data, batch_size=1), pooled)

    def test_l2_penalizes_only_feature_coefficients(self):
        model = StintLinear(2).double()
        with torch.no_grad():
            model.weight.copy_(torch.tensor([2., -3.]))
            model.home_bias.fill_(4.)
        x = torch.tensor([[.2, .4], [.5, -.1]], dtype=torch.float64)
        target = torch.tensor([.5, 1.], dtype=torch.float64)
        total, bce = linear.objective(model, x, target, l2=.1)
        torch.testing.assert_close(total - bce, torch.tensor(.65, dtype=torch.float64))
        plain = F.binary_cross_entropy_with_logits(model.logits_from_difference(x), target)
        expected_bias_gradient = torch.autograd.grad(plain, model.home_bias, retain_graph=True)[0]
        actual_bias_gradient = torch.autograd.grad(total, model.home_bias)[0]
        torch.testing.assert_close(actual_bias_gradient, expected_bias_gradient)

    def test_known_soft_label_problem_decreases_objective_and_reaches_stationarity(self):
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(120, 3, generator=generator, dtype=torch.float64)
        target = torch.sigmoid(x @ torch.tensor([.8, -.6, .4], dtype=torch.float64) + .2)
        model = StintLinear(3).double()
        config = settings()
        config.update(gradient_tolerance=1e-9, change_tolerance=1e-14)
        initial = float(linear.objective(model, x, target, config["l2"])[0].detach())
        history, solved = linear.fit(model, x, target, config)
        self.assertLess(solved["final_objective"], initial - .03)
        self.assertLess(solved["final_gradient_inf"], 1e-7)
        self.assertEqual(solved["function_evaluations"], len(history))
        self.assertEqual([r["function_evaluation"] for r in history], list(range(len(history))))
        final, _ = linear.objective(model, x, target, config["l2"])
        self.assertAlmostEqual(solved["final_objective"], float(final.detach()), places=12)
        self.assertGreater(solved["iterations"], 0)


class LinearIntegrationTests(unittest.TestCase):
    def test_train_only_checkpoint_resume_and_test_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "run"
            data.mkdir()
            names = [f"feature_{i}" for i in range(507)]
            rng = np.random.default_rng(42)
            np.save(data / "profiles.npy", rng.normal(size=(10, 507)).astype(np.float32))
            (data / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
            (data / "preprocessing.json").write_text(json.dumps(dict(feature_names=names, clip_percentiles=[3., 97.])))
            np.savez_compressed(data / "train.npz", **partition([1., 0., .5, 0., 1., .5]))
            np.savez_compressed(data / "dev.npz", **partition([0., .5, 1.], first_row=6))
            config = settings()
            torch.set_num_threads(1)
            # There is deliberately no test file while fitting.
            measured = linear.train_seed(data, output, 42, config)
            self.assertFalse(measured["test_evaluated"])
            self.assertEqual(measured["train"]["model"]["ties"], 2)
            self.assertEqual(measured["parameter_count"], 508)
            self.assertFalse((output / "test_metrics.json").exists())
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            self.assertNotIn("test.npz", saved["input_sha256"])
            self.assertTrue(all(p.dtype == torch.float64 for p in saved["state_dict"].values()))
            self.assertEqual(linear.train_seed(data, output, 42, config, resume=True), measured)
            with self.assertRaisesRegex(ValueError, "settings or input hashes differ"):
                linear.train_seed(data, output, 42, dict(config, l2=.01), resume=True)
            np.savez_compressed(data / "test.npz", **partition([.5, 1., 0.], first_row=9))
            evaluated = linear.evaluate(data, output, config)
            self.assertEqual(evaluated["model"]["examples"], 3)
            self.assertEqual(evaluated["model"]["decisive_examples"], 2)
            self.assertEqual(evaluated["model"]["ties"], 1)
            with np.load(output / "test_predictions.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["row_indices"], [9, 10, 11])
                self.assertEqual(metrics(archive["logit"], archive["target"]), evaluated["model"])
            profiles = np.load(data / "profiles.npy")
            profiles[0, 0] += 1
            np.save(data / "profiles.npy", profiles)
            with self.assertRaisesRegex(ValueError, "settings or input hashes differ"):
                linear.train_seed(data, output, 42, config, resume=True)

    def test_three_models_are_frozen_before_any_test_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "outputs"
            config = settings()
            trained, evaluated = [], []
            score = metrics(np.zeros(3), np.array([0., .5, 1.]))

            def fake_train(directory, destination, seed, requested, **kwargs):
                destination.mkdir(parents=True)
                (destination / "best.pt").write_bytes(str(seed).encode())
                trained.append(seed)
                return dict(seed=seed, train={"model": score}, dev={"model": score},
                            optimization={"final_gradient_inf": 0.})

            def fake_evaluate(directory, destination, requested):
                frozen = linear.read_json(output / "frozen_models.json")
                self.assertEqual(trained, [42, 43, 44])
                self.assertFalse(frozen["test_evaluated_at_freeze"])
                self.assertEqual(set(frozen["checkpoint_sha256"]), {"42", "43", "44"})
                seed = int(destination.name.removeprefix("seed_"))
                evaluated.append(seed)
                return dict(seed=seed, model=score, constant_baseline=score, input_sha256={"test.npz": str(seed)})

            with patch.object(linear, "train_seed", side_effect=fake_train), \
                 patch.object(linear, "evaluate", side_effect=fake_evaluate):
                summary = linear.run_baseline(root / "data", output, config, mlp_output_dir=None)
            self.assertEqual(evaluated, [42, 43, 44])
            self.assertEqual(len(summary["results"]), 3)
            self.assertTrue((output / "RESULTS.md").is_file())

    def test_mlp_comparison_rejects_different_saved_datasets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mlp = root / "mlp"
            mlp.mkdir()
            config = settings()
            score = metrics(np.zeros(3), np.array([0., .5, 1.]))
            tests = [dict(seed=seed, model=score, constant_baseline=score,
                          input_sha256={"test.npz": str(seed)}) for seed in config["seeds"]]
            previous = [dict(seed=row["seed"], metrics=dict(model=score, input_sha256=row["input_sha256"]))
                        for row in tests]
            previous = copy.deepcopy(previous)
            previous[0]["metrics"]["input_sha256"]["test.npz"] = "different"
            (mlp / "test_summary.json").write_text(json.dumps(dict(results=previous)))
            with self.assertRaisesRegex(ValueError, "identical prepared data/test splits"):
                linear.report(root, config, [], tests, mlp)


if __name__ == "__main__":
    unittest.main()
