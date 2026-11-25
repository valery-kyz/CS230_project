"""Alternative-model training, checkpoint restoration, and memorization paths."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.stints_unfiltered_bce import memorization, train


class TaggedLinear(nn.Module):
    """A distinct checkpoint layout/config that StintMLP cannot accept."""

    def __init__(self, feature_count=507, dropout=0., pooling="pma"):
        super().__init__()
        self.config = dict(feature_count=feature_count, dropout=dropout, pooling=pooling)
        self.coefficient = nn.Parameter(torch.zeros(feature_count))
        self.home_bias = nn.Parameter(torch.zeros(()))

    def forward(self, home, away):
        return (home.mean(1) - away.mean(1)) @ self.coefficient + self.home_bias


def partition(target, rows):
    count = len(target)
    return dict(home_indices=np.tile(np.arange(5, dtype=np.int64), (count, 1)),
                away_indices=np.tile(np.arange(5, 10, dtype=np.int64), (count, 1)),
                target=np.asarray(target, np.float32), row_indices=np.asarray(rows, np.int64))


def prepared_inputs(directory):
    directory.mkdir()
    values = np.random.default_rng(42).normal(size=(10, 507)).astype(np.float32)
    names = [f"feature_{i}" for i in range(507)]
    np.save(directory / "profiles.npy", values)
    (directory / "feature_manifest.json").write_text(json.dumps(dict(feature_names=names, context_features=[])))
    (directory / "preprocessing.json").write_text(json.dumps(dict(feature_names=names, clip_percentiles=[3., 97.])))
    np.savez_compressed(directory / "train.npz", **partition([0., .5, 1., 1., .5, 0.], range(6)))
    np.savez_compressed(directory / "dev.npz", **partition([0., .5, 1.], range(6, 9)))
    return values


class ModelFactoryTests(unittest.TestCase):
    def test_custom_model_trains_and_restores_for_delayed_test_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, output = root / "data", root / "run"
            profiles = prepared_inputs(directory)
            config = dict(epochs=1, batch_size=3, patience=12, threads=1, learning_rate=.001,
                          l2=.001, min_delta=.0001, dropout=0., device="cpu", seed=42,
                          model_config=dict(feature_count=507, pooling="pma"))
            # There is no test archive while fitting; the selected factory has
            # incompatible parameters/config with the default StintMLP.
            with patch.object(train, "loss_plot", wraps=train.loss_plot) as plot:
                result = train.run(directory, output, config, model_class=TaggedLinear)
            self.assertEqual(plot.call_args.kwargs["title"], "No-context attention + PMA")
            self.assertFalse(result["test_evaluated"])
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(set(saved["state_dict"]), {"coefficient", "home_bias"})
            self.assertEqual(saved["model_config"]["pooling"], "pma")
            self.assertEqual(train.read_json(output / "config.json")["parameter_count"], 508)

            test = partition([.5, 1., 0.], range(9, 12))
            np.savez_compressed(directory / "test.npz", **test)
            evaluated = train.evaluate_test(directory, output, model_class=TaggedLinear)
            restored = TaggedLinear(**saved["model_config"])
            restored.load_state_dict(saved["state_dict"])
            with torch.no_grad():
                expected = restored(torch.from_numpy(profiles[test["home_indices"]]),
                                    torch.from_numpy(profiles[test["away_indices"]])).numpy()
            with np.load(output / "test_predictions.npz") as predictions:
                np.testing.assert_array_equal(predictions["logit"], expected)
                np.testing.assert_array_equal(predictions["row_indices"], test["row_indices"])
            self.assertEqual(evaluated["model"], train.metrics(expected, test["target"]))
            self.assertEqual(evaluated["model"]["ties"], 1)

    def test_memorization_uses_custom_factory_and_saves_its_checkpoint(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fit"
            rng = np.random.default_rng(5)
            home = torch.from_numpy(rng.normal(size=(6, 5, 507)).astype(np.float32))
            away = torch.from_numpy(rng.normal(size=(6, 5, 507)).astype(np.float32))
            target = torch.tensor([0., .5, 1., 0., .5, 1.])
            config = memorization.read_json(memorization.ROOT / "memorization_config.json")
            config.update(max_updates=2, evaluate_every=1,
                          model_config=dict(feature_count=507, pooling="pma"))
            result = memorization.fit_subset(home, away, target, config, 42, output,
                                             model_class=TaggedLinear)
            self.assertEqual(result["parameter_count"], 508)
            self.assertFalse(result["dev_used"])
            self.assertFalse(result["test_used"])
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["model_config"]["dropout"], 0.)
            self.assertEqual(saved["model_config"]["pooling"], "pma")
            restored = TaggedLinear(**saved["model_config"])
            restored.load_state_dict(saved["state_dict"])
            with torch.no_grad():
                expected = restored(home, away).numpy()
            with np.load(output / "predictions.npz") as predictions:
                np.testing.assert_array_equal(predictions["logit"], expected)
            self.assertEqual(result["final"], memorization.measure(expected, target.numpy(), config))


if __name__ == "__main__":
    unittest.main()
