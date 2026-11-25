"""Integration checks for matched training, held-out isolation, and checkpoints."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from experiments.stints_shared_mlp import train
from experiments.stints_shared_mlp.data import build_vocabulary, load_split
from experiments.stints_shared_mlp.losses import StintObjective
from experiments.stints_shared_mlp.metrics import duration_metrics, point_metrics
from experiments.stints_shared_mlp.model import build_model
from experiments.stints_shared_mlp.trainer import ScoringTrainer


class TrainingTests(unittest.TestCase):
    def setUp(self):
        train.configure_runtime(42, 1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "prepared"
        self.data.mkdir()
        self.config = dict(
            epochs=1, batch_size=2, patience=2, threads=1, seed=42,
            model_config=dict(feature_count=3, player_embedding_dim=2,
                              encoder_hidden_dim=6, pooled_dim=4, scorer_hidden_dim=5,
                              embedding_l2=.001))
        random = np.random.default_rng(12)
        fixtures = dict(
            train=([[0, 3], [0, 0], [6, 2], [1, 2], [3, 0]], [.1, 15, 45, 90, 180]),
            dev=([[0, 0], [1, 2], [4, 1]], [5, 60, 150]),
            test=([[0, 1], [3, 2]], [10, 120]))
        self.targets = {}
        for block, (name, (points, seconds)) in enumerate(fixtures.items()):
            target = np.asarray(points, np.float32)
            self.targets[name] = target
            count = len(target)
            arrays = dict(home=random.normal(size=(count, 5, 3)).astype(np.float32),
                          away=random.normal(size=(count, 5, 3)).astype(np.float32),
                          margin=target[:, 0] - target[:, 1],
                          duration_seconds=np.asarray(seconds, np.float32))
            np.savez(self.data / f"{name}.npz", **arrays)
            audit = pd.DataFrame(dict(
                game_id=[f"{name}_game{index}" for index in range(count)],
                stint_id=["stint1"] * count, game_date=[f"202{block + 1}-01-01"] * count,
                array_index=np.arange(count), split=[name] * count,
                home_points=target[:, 0], away_points=target[:, 1], duration_seconds=seconds,
                start_period=[1] * count, start_seconds_remaining=[600.] * count,
                start_home_points=[0] * count, start_away_points=[0] * count,
                starters_on_court=[10.] * count))
            for side, offset in (("home", 0), ("away", 5)):
                for slot in range(1, 6):
                    audit[f"{side}_player_{slot}_id"] = offset + slot
            audit.to_parquet(self.data / f"{name}_audit.parquet", index=False)
        summary = dict(stint_policy="all", source_stints=10, retained_stints=10, excluded_stints=0,
                       counts={name: {"examples": len(values)} for name, values in self.targets.items()})
        (self.data / "summary.json").write_text(json.dumps(summary))
        names = ["x0", "x1", "x2"]
        (self.data / "feature_manifest.json").write_text(json.dumps(dict(
            feature_names=names, feature_timing="same_season_final")))
        (self.data / "preprocessing.json").write_text(json.dumps(dict(feature_names=names)))

    def tearDown(self):
        keras.backend.clear_session()

    def test_all_objectives_train_without_test_labels_and_restore_for_frozen_evaluation(self):
        original_np_load, original_read_parquet = np.load, pd.read_parquet
        identity_columns = {"game_id", "stint_id", "game_date", "array_index", "split"}

        def guarded_np_load(path, *args, **kwargs):
            filename = Path(path).name if isinstance(path, (str, Path)) else Path(getattr(path, "name", "")).name
            self.assertNotEqual(filename, "test.npz", "Training must not read test tensors")
            return original_np_load(path, *args, **kwargs)

        def guarded_read_parquet(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                columns = kwargs.get("columns")
                self.assertIsNotNone(columns, "Training may read only test identity columns")
                self.assertLessEqual(set(columns), identity_columns)
            return original_read_parquet(path, *args, **kwargs)

        initial_hashes = []
        for loss_name in train.LOSSES:
            with self.subTest(loss=loss_name):
                output = self.root / loss_name
                with patch.object(np, "load", side_effect=guarded_np_load), \
                     patch.object(pd, "read_parquet", side_effect=guarded_read_parquet):
                    result = train.run(self.data, output, self.config | dict(loss_name=loss_name))
                self.assertFalse(result["test_evaluated"])
                self.assertNotIn("test", result)
                config = train.read_json(output / "config.json")
                initial_hashes.append(config["initial_weight_sha256"])
                self.assertEqual(config["checkpoint_metric"], "val_joint_mse")
                self.assertFalse(config["test_used_during_training"])
                self.assertEqual(result["best_epoch"], 1)
                self.assertEqual(result["train"]["metrics"]["examples"], 5)
                self.assertEqual(result["dev"]["metrics"]["examples"], 3)
                network = keras.models.load_model(output / "best.keras")
                objective = train.load_objective(output)
                self.assertEqual(objective.loss_name, loss_name)
                weights = objective.get_weights()
                self.assertEqual(len(weights), 1 if loss_name == "negative_binomial" else 0)
                for expected, actual in zip(result["objective_weights"], weights):
                    np.testing.assert_array_equal(expected, actual)
                if loss_name == "negative_binomial":
                    initial_raw = 2. + math.log(-math.expm1(-2.))
                    self.assertNotAlmostEqual(float(weights[0]), initial_raw, places=6)
                vocabulary = train.read_json(output / "vocabulary.json")
                dev = load_split(self.data, "dev", vocabulary, feature_count=3)
                restored_prediction = train.predict(network, dev, batch_size=2)
                with np.load(output / "dev_predictions.npz", allow_pickle=False) as archive:
                    np.testing.assert_allclose(archive["prediction"], restored_prediction, rtol=0, atol=0)
                self.assertAlmostEqual(
                    result["dev"]["metrics"]["joint_mse"],
                    point_metrics(dev.target, restored_prediction)["joint_mse"], places=10)
                # Final evaluation may write results, but may not refit any state.
                frozen_paths = [output / name for name in (
                    "best.keras", "objective.json", "objective_weights.npz", "vocabulary.json", "preprocessing.json")]
                frozen_before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen_paths}
                with patch.object(train, "build_vocabulary", side_effect=AssertionError("Refitting vocabulary")), \
                     patch.object(keras.Model, "fit", side_effect=AssertionError("Refitting checkpoint")):
                    evaluated = train.evaluate(output, "test")
                self.assertEqual(evaluated["metrics"]["examples"], 2)
                self.assertTrue(train.read_json(output / "metrics.json")["test_evaluated"])
                self.assertEqual(frozen_before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                                 for path in frozen_paths})
        self.assertEqual(len(set(initial_hashes)), 1, "Loss comparisons must share initialization")

    def test_negative_binomial_dispersion_is_tracked_and_optimized(self):
        vocabulary = build_vocabulary(self.data)
        split = load_split(self.data, "train", vocabulary, feature_count=3)
        network = build_model(len(vocabulary) + 1, **self.config["model_config"])
        objective = StintObjective("negative_binomial")
        trainer = ScoringTrainer(network, objective)
        trainer.compile(optimizer=keras.optimizers.Adam(.01), jit_compile=False)
        self.assertTrue(any(variable is objective.raw_concentration for variable in trainer.trainable_variables))
        original = float(objective.raw_concentration.numpy())
        features = {name: tf.convert_to_tensor(value) for name, value in split.features.items()}
        result = trainer.train_step((features, tf.convert_to_tensor(split.target)))
        self.assertNotEqual(float(objective.raw_concentration.numpy()), original)
        self.assertTrue(all(np.isfinite(value.numpy()) for value in result.values()))

    def test_streaming_metrics_weight_examples_globally_in_uneven_batches(self):
        class EchoNetwork(keras.Model):
            def call(self, inputs, training=False):
                return inputs["prediction"]

        objective = StintObjective("duration_huber")
        trainer = ScoringTrainer(EchoNetwork(), objective)
        target = np.array([[0, 0], [1, 1], [0, 0]], np.float32)
        prediction = np.array([[1, 2], [3, 2], [10, 1]], np.float32)
        minutes = np.array([[.1], [1.], [2.]], np.float32)
        for start, end in ((0, 2), (2, 3)):
            result = trainer.test_step((
                {"prediction": tf.constant(prediction[start:end]), "minutes": tf.constant(minutes[start:end])},
                tf.constant(target[start:end])))
        expected = point_metrics(target, prediction)
        for name in ("home", "away", "diff"):
            self.assertAlmostEqual(float(result[f"{name}_mse"]), expected[name]["mse"], places=5)
            self.assertAlmostEqual(float(result[f"{name}_mae"]), expected[name]["mae"], places=5)
        self.assertAlmostEqual(float(result["joint_mse"]), expected["joint_mse"], places=5)
        expected_loss = float(np.mean(objective(target, prediction, minutes)))
        self.assertAlmostEqual(float(result["loss"]), expected_loss, places=5)
        self.assertEqual(sum(value["examples"] for value in duration_metrics(target, prediction, minutes).values()), 3)

    def test_checkpoint_selection_uses_common_dev_metric_and_matching_dispersion(self):
        output = self.root / "checkpoint"
        output.mkdir()
        network = build_model(11, **self.config["model_config"])
        objective = StintObjective("negative_binomial")
        trainer = ScoringTrainer(network, objective)
        checkpoint = train.BestCheckpoint(output)
        checkpoint.set_model(trainer)
        objective.raw_concentration.assign(1.)
        checkpoint.on_epoch_end(0, {"val_joint_mse": 3., "val_loss": 1.})
        self.assertEqual(checkpoint.best_epoch, 1)
        objective.raw_concentration.assign(9.)
        checkpoint.on_epoch_end(1, {"val_joint_mse": 4., "val_loss": .01})
        self.assertEqual(checkpoint.best_epoch, 1)
        self.assertEqual(float(train.load_objective(output).raw_concentration.numpy()), 1.)
        objective.raw_concentration.assign(2.)
        checkpoint.on_epoch_end(2, {"val_joint_mse": 2., "val_loss": 100.})
        self.assertEqual(checkpoint.best_epoch, 3)
        self.assertEqual(float(train.load_objective(output).raw_concentration.numpy()), 2.)
        self.assertEqual(train.read_json(output / "best_checkpoint.json"), dict(epoch=3, val_joint_mse=2.))


if __name__ == "__main__":
    unittest.main()
