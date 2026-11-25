"""Behavioral guarantees of the shared attention regression architecture."""
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_attention_regression.model import build_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.model = build_model(feature_count=7, encoder_hidden_dim=8,
                                 embedding_dim=8, attention_heads=2,
                                 ffn_hidden_dim=16, dropout=0.1,
                                 home_advantage_init=0.7)
        rng = np.random.default_rng(42)
        self.home = rng.normal(size=(3, 5, 7)).astype(np.float32)
        self.away = rng.normal(size=(3, 5, 7)).astype(np.float32)

    def predict(self, home=None, away=None):
        return self.model({"home": self.home if home is None else home,
                           "away": self.away if away is None else away},
                          training=False).numpy()

    def test_default_parameter_count_and_output_shape(self):
        model = build_model()
        self.assertEqual(model.count_params(), 51713)
        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(self.predict().shape, (3, 1))

    def test_player_permutations_do_not_change_predictions(self):
        home_order = [4, 1, 3, 0, 2]
        away_order = [2, 0, 4, 3, 1]
        np.testing.assert_allclose(
            self.predict(self.home[:, home_order], self.away[:, away_order]),
            self.predict(), rtol=1e-5, atol=1e-5)

    def test_team_swap_preserves_home_bias_and_negates_lineup_contribution(self):
        prediction = self.predict()
        swapped = self.predict(self.away, self.home)
        advantage = float(self.model.get_layer("home_advantage").advantage.numpy())
        np.testing.assert_allclose(prediction + swapped, 2 * advantage,
                                   rtol=1e-5, atol=1e-5)

    def test_identical_lineups_predict_home_advantage(self):
        np.testing.assert_allclose(self.predict(self.home, self.home), 0.7,
                                   rtol=1e-5, atol=1e-5)

    def test_all_components_and_home_advantage_receive_gradients(self):
        with tf.GradientTape() as tape:
            prediction = self.model({"home": self.home, "away": self.away}, training=True)
            loss = tf.reduce_mean(tf.square(prediction - 2.0))
        gradients = tape.gradient(loss, self.model.trainable_weights)
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(np.isfinite(gradient.numpy()).all() for gradient in gradients))
        advantage = self.model.get_layer("home_advantage").advantage
        self.assertTrue(any(weight is advantage for weight in self.model.trainable_weights))

    def test_saved_model_roundtrip_preserves_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.keras"
            self.model.save(path)
            restored = keras.models.load_model(path)
            np.testing.assert_allclose(
                restored({"home": self.home, "away": self.away}, training=False).numpy(),
                self.predict(), rtol=1e-6, atol=1e-6)
            self.assertEqual(restored.count_params(), self.model.count_params())

    def test_invalid_configuration_is_rejected(self):
        for config in ({"feature_count": True}, {"embedding_dim": 31},
                       {"attention_heads": 0}, {"dropout": -0.1},
                       {"dropout": float("nan")}, {"home_advantage_init": float("inf")}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_model(**config)


if __name__ == "__main__":
    unittest.main()
