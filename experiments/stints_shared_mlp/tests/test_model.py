"""Architectural guarantees of the shared-weight, duration-aware stint scorer."""
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_shared_mlp.model import build_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.model = build_model(num_players=17, feature_count=7,
                                 player_embedding_dim=3, encoder_hidden_dim=8,
                                 pooled_dim=4, scorer_hidden_dim=6)
        rng = np.random.default_rng(42)
        self.features = dict(
            home_stats=rng.normal(size=(3, 5, 7)).astype(np.float32),
            away_stats=rng.normal(size=(3, 5, 7)).astype(np.float32),
            home_ids=np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [0, 2, 8, 11, 12]], np.int32),
            away_ids=np.array([[6, 7, 8, 9, 10], [1, 2, 3, 4, 5], [0, 3, 9, 13, 16]], np.int32),
            minutes=np.array([[1.0], [0.03], [4.0]], np.float32),
        )

    def predict(self, features=None):
        return self.model(self.features if features is None else features, training=False).numpy()

    def test_default_parameter_count_and_positive_point_pair(self):
        model = build_model(num_players=100)
        self.assertEqual(model.count_params(), 37249 + 8 * 100)
        self.assertEqual(model.output_shape, (None, 2))
        prediction = self.predict()
        self.assertEqual(prediction.shape, (3, 2))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue((prediction > 0).all())

    def test_player_permutations_leave_predictions_unchanged(self):
        features = dict(self.features)
        for side, order in (("home", [4, 1, 3, 0, 2]), ("away", [2, 0, 4, 3, 1])):
            features[f"{side}_stats"] = features[f"{side}_stats"][:, order]
            features[f"{side}_ids"] = features[f"{side}_ids"][:, order]
        np.testing.assert_allclose(self.predict(features), self.predict(), rtol=1e-5, atol=1e-6)

    def test_points_scale_linearly_with_duration(self):
        features = dict(self.features, minutes=self.features["minutes"] * 3.7)
        np.testing.assert_allclose(self.predict(features), self.predict() * 3.7,
                                   rtol=1e-6, atol=1e-6)

    def test_teams_reuse_the_same_trainable_objects(self):
        self.assertEqual(len(self.model.trainable_weights), 9)
        for name in ("player_embeddings", "player_encoder", "team_pooling", "shared_scorer"):
            layer = self.model.get_layer(name)
            self.assertEqual(len(layer._inbound_nodes), 2, name)
        self.assertEqual(self.model.get_layer("home_context").home_flag, 1)
        self.assertEqual(self.model.get_layer("away_context").home_flag, 0)

    def test_unknown_player_embedding_is_zeroed(self):
        original = self.predict()
        layer = self.model.get_layer("player_embeddings")
        values = layer.get_weights()[0]
        values[0] = [1000, -1000, 500]
        layer.set_weights([values])
        np.testing.assert_allclose(self.predict(), original, rtol=0, atol=0)

    def test_both_sides_receive_gradients_from_shared_components(self):
        for column in (0, 1):
            with self.subTest(column=column), tf.GradientTape() as tape:
                prediction = self.model(self.features, training=True)
                loss = tf.reduce_mean(tf.square(prediction[:, column] - 2.0))
            gradients = tape.gradient(loss, self.model.trainable_weights)
            self.assertTrue(all(gradient is not None for gradient in gradients))
            self.assertTrue(all(np.isfinite(tf.convert_to_tensor(gradient).numpy()).all()
                                for gradient in gradients))

    def test_saved_model_roundtrip_preserves_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.keras"
            self.model.save(path)
            restored = keras.models.load_model(path)
            np.testing.assert_allclose(restored(self.features, training=False).numpy(),
                                       self.predict(), rtol=1e-6, atol=1e-6)
            self.assertEqual(restored.count_params(), self.model.count_params())

    def test_invalid_configuration_is_rejected(self):
        for config in (dict(num_players=0), dict(feature_count=True),
                       dict(player_embedding_dim=-1), dict(pooled_dim=0),
                       dict(encoder_hidden_dim=1.2), dict(scorer_hidden_dim=False),
                       dict(embedding_l2=-1), dict(embedding_l2=float("nan")),
                       dict(embedding_l2=True)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_model(**(dict(num_players=17) | config))


if __name__ == "__main__":
    unittest.main()
