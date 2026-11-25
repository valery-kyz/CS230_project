"""Small regression training checks, including saving the inference model."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.stints_attention_regression import data, evaluate, train
from experiments.stints_attention_regression.trainer import StintTrainer


def write_dataset(directory):
    """Create full prepared splits; legacy outcome targets must not be used."""
    rng = np.random.default_rng(4)
    count = 4
    margin = np.array([0, 3, -2, 1], np.float32)
    duration = np.array([30, 60, 120, 240], np.float32)
    counts = {}
    for split, date, game_id in (
        ("train", "2021-01-01", "001"),
        ("dev", "2021-02-01", "002"),
        ("test", "2021-03-01", "003"),
    ):
        np.savez_compressed(
            directory / f"{split}.npz",
            home=rng.normal(size=(count, 5, 3)).astype(np.float32),
            away=rng.normal(size=(count, 5, 3)).astype(np.float32),
            context=np.zeros((count, 2), np.float32),
            margin=margin,
            target=np.where(margin > 0, 1, np.where(margin < 0, 0, 0.5)).astype(np.float32),
            duration_seconds=duration,
        )
        audit = pd.DataFrame({
            "array_index": np.arange(count),
            "game_id": [game_id] * count,
            "stint_id": [f"{game_id}_{i}" for i in range(count)],
            "game_date": pd.to_datetime([date] * count),
            "season": ["2020-21"] * count,
            "season_type": ["Regular Season"] * count,
            "split": [split] * count,
            "home_points": [0, 3, 0, 1],
            "away_points": [0, 0, 2, 0],
            "duration_seconds": duration,
            "start_period": [4, 1, 1, 1],
            "start_seconds_remaining": [300, 600, 500, 300],
            "start_home_points": [100, 0, 0, 0],
            "start_away_points": [70, 0, 0, 0],
            "starters_on_court": [0, 10, 10, 10],
            "start_tenths": [0, 1000, 3000, 6000],
            "end_tenths": np.array([0, 1000, 3000, 6000]) + duration * 10,
            "margin": margin,
            "garbage_time": [True, False, False, False],
        })
        audit.to_parquet(directory / f"{split}_audit.parquet", index=False)
        counts[split] = {"examples": count, "games": 1}
    (directory / "summary.json").write_text(json.dumps({
        "model": "stints", "stint_policy": "all", "counts": counts,
        "source_stints": count * 3, "retained_stints": count * 3, "excluded_stints": 0,
        "splits": {"train_end": "2021-01-31", "dev_end": "2021-02-28"},
    }))
    (directory / "feature_manifest.json").write_text(json.dumps({
        "feature_names": ["feature_0", "feature_1", "feature_2"],
        "feature_count": 3, "feature_timing": "same_season_final",
        "sample_unit": "stints", "target": "legacy win/tie/loss target",
    }))
    (directory / "preprocessing.json").write_text(json.dumps({
        "feature_names": ["feature_0", "feature_1", "feature_2"],
        "fit_scope": "training only",
    }))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "data"
        self.directory.mkdir()
        write_dataset(self.directory)

    def test_trainer_reports_unweighted_metrics_with_weighted_objective(self):
        split = data.load_split(self.directory, "train", feature_count=3)
        home = keras.Input((5, 3), name="home")
        away = keras.Input((5, 3), name="away")
        combined = keras.layers.Add()([home, away])
        pooled = keras.layers.GlobalAveragePooling1D()(combined)
        prediction = keras.layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros")(pooled)
        network = keras.Model({"home": home, "away": away}, prediction)
        trainer = StintTrainer(network, loss_config={
            "short_stint_weight": 0.25, "garbage_time_weight": 0.5,
        })
        trainer.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), run_eagerly=True)
        targets = {"margin": split.target, **split.metadata}
        # Uneven batches distinguish a global weighted mean from a mean of batch ratios.
        result = trainer.evaluate(split.features, targets, batch_size=3, verbose=0, return_dict=True)
        self.assertAlmostEqual(float(result["mse"]), 3.5, places=5)
        self.assertAlmostEqual(float(result["mae"]), 1.5, places=5)
        self.assertAlmostEqual(float(result["rmse"]), np.sqrt(3.5), places=5)
        weights = np.array([0.25 ** 0.75 * 0.5, 0.5, 1.0, 1.0])
        expected = np.sum(weights * np.array([0.0, 9.0, 4.0, 1.0])) / weights.sum()
        self.assertAlmostEqual(float(result["loss"]), float(expected), places=5)
        before = [value.copy() for value in network.get_weights()]
        updated = trainer.train_on_batch(split.features, targets, return_dict=True)
        self.assertTrue(np.isfinite(updated["loss"]))
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, network.get_weights())))

    def test_training_saves_inference_checkpoint_without_reading_test_split(self):
        output = self.root / "run"
        config = {
            "model_config": {
                "feature_count": 3, "encoder_hidden_dim": 8, "embedding_dim": 4,
                "attention_heads": 2, "ffn_hidden_dim": 8, "dropout": 0.0,
                "home_advantage_init": 0.0,
            },
            "loss_config": {"short_stint_weight": 0.7, "garbage_time_weight": 0.8},
            "epochs": 2, "batch_size": 4, "learning_rate": 0.001,
            "patience": 2, "min_delta": 0.0, "seed": 42, "threads": 1,
        }
        with patch.object(train, "load_split", wraps=data.load_split) as load:
            result = train.run(self.directory, output, config)
        self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "dev"])
        self.assertFalse(result["test_evaluated"])
        self.assertTrue((output / "best.keras").is_file())
        self.assertTrue((output / "config.json").is_file())
        self.assertTrue((output / "metrics.json").is_file())
        saved_config = json.loads((output / "config.json").read_text())
        self.assertEqual(saved_config["objective"], "point_difference")
        self.assertEqual(saved_config["checkpoint_metric"], "val_mse")
        self.assertEqual(saved_config["loss_config"]["short_stint_weight"], 0.7)
        self.assertEqual(saved_config["loss_config"]["garbage_time_weight"], 0.8)
        saved_manifest = json.loads((output / "feature_manifest.json").read_text())
        self.assertEqual(saved_manifest["target_type"], "point_difference")
        self.assertEqual(saved_manifest["source_target"], "legacy win/tie/loss target")
        with (output / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        self.assertTrue(history)
        self.assertTrue(all(np.isfinite(float(row["val_mse"])) for row in history))
        with patch.object(evaluate, "load_split", wraps=data.load_split) as load:
            evaluation = evaluate.run(output / "best.keras", self.directory, split="dev", batch_size=4)
        self.assertEqual([call.args[1] for call in load.call_args_list], ["dev"])
        self.assertEqual(evaluation["split"], "dev")
        self.assertIn("mse", evaluation["metrics"])
        self.assertIn("mae", evaluation["metrics"])
        self.assertIn("rmse", evaluation["metrics"])
        self.assertAlmostEqual(
            evaluation["metrics"]["mse"], min(float(row["val_mse"]) for row in history), places=4,
        )
        model = keras.models.load_model(output / "best.keras")
        dev = data.load_split(self.directory, "dev", feature_count=3)
        prediction = np.asarray(model(dev.features, training=False))
        self.assertEqual(prediction.shape, (4, 1))
        self.assertTrue(np.isfinite(prediction).all())
        held_out = evaluate.run(output / "best.keras", self.directory, split="test", batch_size=4)
        self.assertEqual(held_out["metrics"]["examples"], 4)
        audit_path = self.directory / "test_audit.parquet"
        audit = pd.read_parquet(audit_path)
        audit["game_id"] = "001"  # A held-out stint must not share a training game.
        audit.to_parquet(audit_path, index=False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate.run(output / "best.keras", self.directory, split="test", batch_size=4)
        train_audit_path = self.directory / "train_audit.parquet"
        audit = pd.read_parquet(train_audit_path)
        audit["changed_after_training"] = True
        audit.to_parquet(train_audit_path, index=False)
        with self.assertRaisesRegex(ValueError, "data changed"):
            evaluate.run(output / "best.keras", self.directory, split="dev", batch_size=4)

    def test_context_training_and_evaluation_use_starting_state(self):
        for split in ("train", "dev"):
            path = self.directory / f"{split}.npz"
            with np.load(path) as archive:
                arrays = {key: archive[key] for key in archive.files}
            audit = pd.read_parquet(self.directory / f"{split}_audit.parquet")
            arrays["context"] = np.column_stack((
                (audit.start_home_points - audit.start_away_points) / 20.,
                audit.start_tenths / 600. / 48.)).astype(np.float32)
            np.savez_compressed(path, **arrays)
        config = dict(model_config=dict(feature_count=3, encoder_hidden_dim=8, embedding_dim=4,
                                       attention_heads=2, ffn_hidden_dim=8, dropout=0., use_context=True),
                      epochs=1, batch_size=4, threads=1)
        output = self.root / "context_run"
        result = train.run(self.directory, output, config)
        self.assertEqual(set(result["context_coefficients"]),
                         {"starting_margin", "margin_times_elapsed", "lineup_times_elapsed"})
        with patch.object(evaluate, "load_split", wraps=data.load_split) as load:
            measured = evaluate.run(output / "best.keras", self.directory, "dev", batch_size=4)
        self.assertTrue(load.call_args.kwargs["use_context"])
        self.assertTrue(np.isfinite(measured["metrics"]["mse"]))


if __name__ == "__main__":
    unittest.main()
