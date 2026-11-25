"""Starting-context invariants and train/dev-only linear regression checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import pandas as pd

from experiments.stints_attention_regression import data, linear_baseline
from experiments.stints_attention_regression.model import build_model
from experiments.stints_attention_regression.starting_context import StartingContext
from experiments.stints_attention_regression.tests.test_training import write_dataset


class StartingContextTests(unittest.TestCase):
    def test_zero_initialization_and_explicit_score_clock_correction(self):
        layer = StartingContext()
        difference = np.array([[2.0], [-1.0]], np.float32)
        context = np.array([[1.0, 0.25], [-0.5, 0.75]], np.float32)
        np.testing.assert_array_equal(layer([difference, context]).numpy(), difference)
        layer.coefficients.assign([2.0, 3.0, 4.0])
        margin, elapsed = context[:, :1], context[:, 1:2]
        expected = difference + 2 * margin + 3 * margin * elapsed + 4 * difference * elapsed
        np.testing.assert_allclose(layer([difference, context]).numpy(), expected)

    def test_context_model_serialization_permutations_and_team_swap(self):
        keras.utils.set_random_seed(42)
        model = build_model(feature_count=3, encoder_hidden_dim=8, embedding_dim=4,
                            attention_heads=2, ffn_hidden_dim=8, dropout=0.0,
                            home_advantage_init=0.7, use_context=True)
        model.get_layer("starting_context").coefficients.assign([0.2, -0.4, 0.3])
        rng = np.random.default_rng(42)
        home = rng.normal(size=(3, 5, 3)).astype(np.float32)
        away = rng.normal(size=(3, 5, 3)).astype(np.float32)
        context = np.array([[1.0, 0.25], [-0.5, 0.5], [0.0, 0.75]], np.float32)
        inputs = dict(home=home, away=away, context=context)
        prediction = model(inputs, training=False).numpy()
        reordered = dict(home=home[:, [4, 1, 0, 3, 2]],
                         away=away[:, [2, 0, 3, 1, 4]], context=context)
        np.testing.assert_allclose(model(reordered, training=False).numpy(), prediction,
                                   rtol=1e-5, atol=1e-5)
        reversed_context = context.copy()
        reversed_context[:, 0] *= -1
        swapped = model(dict(home=away, away=home, context=reversed_context), training=False).numpy()
        np.testing.assert_allclose(prediction + swapped, 1.4, rtol=1e-5, atol=1e-5)
        self.assertEqual({tensor.name for tensor in model.inputs}, {"home", "away", "context"})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "context.keras"
            model.save(path)
            restored = keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(restored(inputs, training=False).numpy(), prediction,
                                       rtol=1e-6, atol=1e-6)
        self.assertEqual(build_model(use_context=True).count_params(), 51716)

    def test_context_loader_checks_score_and_starting_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_dataset(directory)
            audit = pd.read_parquet(directory / "train_audit.parquet")
            with np.load(directory / "train.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            expected = np.column_stack(((audit.start_home_points - audit.start_away_points) / 20.,
                                        audit.start_tenths / 600. / 48.)).astype(np.float32)
            arrays["context"] = expected.copy()
            np.savez_compressed(directory / "train.npz", **arrays)
            loaded = data.load_split(directory, "train", feature_count=3, use_context=True)
            np.testing.assert_array_equal(loaded.features["context"], expected)
            self.assertEqual(set(loaded.features), {"home", "away", "context"})
            for column in (0, 1):
                with self.subTest(column=column):
                    arrays["context"] = expected.copy()
                    arrays["context"][0, column] += 0.25
                    np.savez_compressed(directory / "train.npz", **arrays)
                    with self.assertRaisesRegex(ValueError, "context differs"):
                        data.load_split(directory, "train", feature_count=3, use_context=True)


class LinearBaselineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "data"
        self.directory.mkdir()
        write_dataset(self.directory)

    def write_signal(self, *, context_signal):
        """Keep valid audit/NPZ alignment while replacing the small synthetic signal."""
        rng = np.random.default_rng(17)
        summary_path = self.directory / "summary.json"
        summary = json.loads(summary_path.read_text())
        for split, count in (("train", 32), ("dev", 16)):
            path = self.directory / f"{split}_audit.parquet"
            template = pd.read_parquet(path).iloc[[0]]
            audit = pd.concat([template] * count, ignore_index=True)
            home = np.repeat(rng.integers(-2, 3, size=(count, 1, 3)), 5, axis=1).astype(np.float32)
            away = np.repeat(rng.integers(-2, 3, size=(count, 1, 3)), 5, axis=1).astype(np.float32)
            difference = home.mean(axis=1) - away.mean(axis=1)
            starting_margin = rng.integers(-3, 4, size=count)
            elapsed = rng.choice(np.array([0.125, 0.375, 0.625, 0.875]), size=count)
            context = np.column_stack((starting_margin, elapsed)).astype(np.float32)
            if context_signal:
                target = (5 * starting_margin + 8 * starting_margin * elapsed + 1).astype(np.float32)
            else:
                target = (difference @ np.array([2, -3, 1], np.float32) + 1).astype(np.float32)
            duration = np.full(count, 60, np.float32)
            np.savez_compressed(self.directory / f"{split}.npz", home=home, away=away,
                                context=context, margin=target, target=np.zeros(count, np.float32),
                                duration_seconds=duration)
            audit["array_index"] = np.arange(count)
            audit["stint_id"] = [f"{split}_{index}" for index in range(count)]
            audit["home_points"] = np.maximum(target, 0).astype(int)
            audit["away_points"] = np.maximum(-target, 0).astype(int)
            audit["margin"] = target
            audit["duration_seconds"] = duration
            audit["start_home_points"] = 100 + 20 * starting_margin
            audit["start_away_points"] = 100
            audit["start_tenths"] = (elapsed * 48 * 600).astype(int)
            audit["end_tenths"] = audit.start_tenths + duration * 10
            audit["start_period"] = (elapsed * 4).astype(int) + 1
            audit["start_seconds_remaining"] = 360
            audit["starters_on_court"] = 10
            audit["garbage_time"] = False
            audit.to_parquet(path, index=False)
            summary["counts"][split]["examples"] = count
        summary["source_stints"] = summary["retained_stints"] = 52
        summary_path.write_text(json.dumps(summary))
        # A successful fit demonstrates that neither test artifact was opened.
        (self.directory / "test.npz").write_bytes(b"Test tensors must remain unread")
        (self.directory / "test_audit.parquet").write_bytes(b"Test audit must remain unread")

    def fit(self):
        output = self.root / "linear"
        with redirect_stdout(io.StringIO()):
            result = linear_baseline.run(self.directory, output, penalties=(0.0, 0.1), batch_rows=7)
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["selection_metric"], "unweighted dev MSE")
        self.assertTrue((output / "metrics.json").is_file())
        self.assertTrue((output / "ridge_search.csv").is_file())
        return result, output

    def test_streamed_ridge_recovers_known_player_signal_without_test_reads(self):
        self.write_signal(context_signal=False)
        result, output = self.fit()
        selected = result["selected"]["players_only"]
        self.assertEqual(selected["penalty"], 0.0)
        self.assertLess(selected["dev"]["mse"], 1e-12)
        self.assertLess(selected["dev"]["mse"], selected["dev"]["constant_mse"])
        with np.load(output / "players_only.npz", allow_pickle=False) as saved:
            np.testing.assert_allclose(saved["coefficients"], [2, -3, 1, 0, 0], atol=1e-8)
            self.assertAlmostEqual(float(saved["intercept"]), 1.0, places=8)

    def test_context_signal_improves_over_players_and_constant_baselines(self):
        self.write_signal(context_signal=True)
        result, output = self.fit()
        players, context = (result["selected"][key] for key in ("players_only", "with_context"))
        self.assertLess(context["dev"]["mse"], 1e-12)
        self.assertLess(context["dev"]["mse"], players["dev"]["mse"] * 1e-6)
        self.assertLess(context["dev"]["mse"], context["dev"]["constant_mse"] * 1e-6)
        with np.load(output / "with_context.npz", allow_pickle=False) as saved:
            np.testing.assert_allclose(saved["coefficients"], [0, 0, 0, 5, 8], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
