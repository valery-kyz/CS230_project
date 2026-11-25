"""Global metrics, common evaluation labels, and identity updates in training."""
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_outcome_labels.model import build_model
from experiments.stints_outcome_labels.targets import make_targets, per_example_bce
from experiments.stints_outcome_labels.trainer import OutcomeTrainer


class TrainerTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)

    def test_uneven_batches_use_global_metrics_and_exclude_actual_ties_from_accuracy(self):
        class EchoNetwork(keras.Model):
            def call(self, features, training=False):
                return features["prediction"]

        trainer = OutcomeTrainer(EchoNetwork(), "soft")
        outcome = np.array([[1.], [0.], [.5], [1.], [0.]], np.float32)
        training = np.array([[.7], [.2], [.5], [.8], [.1]], np.float32)
        prediction = np.array([[.8], [.7], [.5], [.5], [.1]], np.float32)
        for start, end in ((0, 3), (3, 5)):
            result = trainer.test_step((
                {"prediction": tf.constant(prediction[start:end])},
                {"training": tf.constant(training[start:end]), "outcome": tf.constant(outcome[start:end])}))
        self.assertAlmostEqual(float(result["training_bce"]), float(tf.reduce_mean(per_example_bce(training, prediction))), places=6)
        self.assertAlmostEqual(float(result["outcome_bce"]), float(tf.reduce_mean(per_example_bce(outcome, prediction))), places=6)
        self.assertAlmostEqual(float(result["score_mse"]), float(np.mean((prediction - outcome) ** 2)), places=6)
        self.assertAlmostEqual(float(result["non_tie_accuracy"]), .5, places=6)
        self.assertNotAlmostEqual(float(result["training_bce"]), float(result["outcome_bce"]), places=3)

    def test_both_targets_update_real_embeddings_and_include_regularization(self):
        random = np.random.default_rng(9)
        features = dict(home_stats=random.normal(size=(3, 5, 3)).astype(np.float32),
                        away_stats=random.normal(size=(3, 5, 3)).astype(np.float32),
                        home_ids=np.tile(np.arange(1, 6, dtype=np.int32), (3, 1)),
                        away_ids=np.tile(np.arange(6, 11, dtype=np.int32), (3, 1)),
                        minutes=np.array([[1.], [2.], [3.]], np.float32))
        points = np.array([[6, 2], [2, 6], [3, 3]], np.float32)
        for kind in ("soft", "outcome"):
            with self.subTest(kind=kind):
                network = build_model(11, feature_count=3, player_embedding_dim=2,
                                      encoder_hidden_dim=8, pooled_dim=4, scorer_hidden_dim=6,
                                      embedding_l2=.01)
                trainer = OutcomeTrainer(network, kind)
                trainer.compile(optimizer=keras.optimizers.Adam(.01), jit_compile=False)
                targets = dict(training=make_targets(points, features["minutes"], kind),
                               outcome=make_targets(points, features["minutes"], "outcome"))
                before = network.get_layer("player_embeddings").get_weights()[0].copy()
                result = trainer.train_on_batch(features, targets, return_dict=True)
                after = network.get_layer("player_embeddings").get_weights()[0]
                self.assertFalse(np.array_equal(before[1:], after[1:]))
                self.assertGreater(result["regularization"], 0)
                self.assertAlmostEqual(result["loss"], result["training_bce"] + result["regularization"], places=5)
                self.assertTrue(all(np.isfinite(value) for value in result.values()))

    def test_invalid_kind_targets_or_explicit_weights_fail(self):
        with self.assertRaises(ValueError):
            OutcomeTrainer(keras.Sequential(), "unknown")
        class EchoNetwork(keras.Model):
            def call(self, features, training=False):
                return features["prediction"]
        trainer = OutcomeTrainer(EchoNetwork())
        with self.assertRaises(ValueError):
            trainer.test_step(({"prediction": tf.constant([[.6]])}, {"outcome": tf.constant([[1.]])}))
        with self.assertRaises(tf.errors.InvalidArgumentError):
            trainer.test_step(({"prediction": tf.constant([[.6]])},
                               {"training": tf.constant([[.7]]), "outcome": tf.constant([[.7]])}))
        with self.assertRaises(ValueError):
            trainer.test_step(({"prediction": tf.constant([[.6]])},
                               {"training": tf.constant([[1.]]), "outcome": tf.constant([[1.]])},
                               tf.constant([1.])))


if __name__ == "__main__":
    unittest.main()
