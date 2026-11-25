"""Architectural checks for one duration-conditioned outcome score."""
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_outcome_labels.model import build_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.network = build_model(17, feature_count=7, player_embedding_dim=3,
                                   encoder_hidden_dim=8, pooled_dim=4, scorer_hidden_dim=6)
        random = np.random.default_rng(8)
        self.features = dict(
            home_stats=random.normal(size=(3, 5, 7)).astype(np.float32),
            away_stats=random.normal(size=(3, 5, 7)).astype(np.float32),
            home_ids=np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [0, 2, 8, 11, 12]], np.int32),
            away_ids=np.array([[6, 7, 8, 9, 10], [1, 2, 3, 4, 5], [0, 3, 9, 13, 16]], np.int32),
            minutes=np.array([[1.], [2.], [4.]], np.float32))

    def predict(self, features=None):
        return np.asarray(self.network(self.features if features is None else features, training=False))

    def test_output_shape_bounds_and_shared_player_representation(self):
        output = self.predict()
        self.assertEqual(output.shape, (3, 1))
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(((output > 0) & (output < 1)).all())
        for name in ("player_embeddings", "player_encoder", "team_pooling"):
            self.assertEqual(len(self.network.get_layer(name)._inbound_nodes), 2)
        self.assertEqual(len(self.network.trainable_weights), 9)

    def test_lineup_permutations_preserve_score(self):
        features = dict(self.features)
        for side, order in (("home", [4, 1, 3, 0, 2]), ("away", [2, 4, 0, 3, 1])):
            features[f"{side}_stats"] = features[f"{side}_stats"][:, order]
            features[f"{side}_ids"] = features[f"{side}_ids"][:, order]
        np.testing.assert_allclose(self.predict(features), self.predict(), rtol=1e-5, atol=1e-6)

    def test_unknown_identity_vector_is_zero_masked(self):
        prediction = self.predict()
        embeddings = self.network.get_layer("player_embeddings")
        weights = embeddings.get_weights()[0]
        weights[0] = [1000., -1000., 500.]
        embeddings.set_weights([weights])
        np.testing.assert_array_equal(self.predict(), prediction)

    def test_duration_and_log_duration_directly_control_head(self):
        head = self.network.get_layer("outcome_head")
        kernel, bias = head.get_layer("hidden").get_weights()
        kernel[:] = 0
        bias[:] = 0
        kernel[-2, 0], kernel[-1, 0] = 1., .5
        head.get_layer("hidden").set_weights([kernel, bias])
        output_kernel, output_bias = head.get_layer("outcome_score").get_weights()
        output_kernel[:] = 0
        output_kernel[0, 0] = 1.
        output_bias[:] = 0
        head.get_layer("outcome_score").set_weights([output_kernel, output_bias])
        minutes = self.features["minutes"]
        expected = 1. / (1. + np.exp(-(minutes + .5 * np.log(minutes))))
        np.testing.assert_allclose(self.predict(), expected, rtol=1e-6)
        self.assertGreater(self.predict()[2, 0], self.predict()[0, 0])

    def test_gradients_reach_embedding_encoder_and_head(self):
        with tf.GradientTape() as tape:
            prediction = self.network(self.features, training=True)
            loss = tf.reduce_mean(tf.square(prediction - .8))
        gradients = tape.gradient(loss, self.network.trainable_weights)
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(np.isfinite(tf.convert_to_tensor(gradient)).all() for gradient in gradients))

    def test_safe_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "outcome.keras"
            self.network.save(path)
            restored = keras.models.load_model(path)
            np.testing.assert_array_equal(np.asarray(restored(self.features, training=False)), self.predict())

    def test_invalid_duration_and_configuration_fail(self):
        for minutes in (np.zeros((3, 1), np.float32), np.full((3, 1), np.nan, np.float32)):
            with self.subTest(minutes=minutes), self.assertRaises(tf.errors.InvalidArgumentError):
                self.predict(dict(self.features, minutes=minutes))
        for change in (dict(num_players=0), dict(feature_count=True), dict(player_embedding_dim=-1),
                       dict(pooled_dim=0), dict(embedding_l2=-1), dict(embedding_l2=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_model(**(dict(num_players=17) | change))


if __name__ == "__main__":
    unittest.main()
