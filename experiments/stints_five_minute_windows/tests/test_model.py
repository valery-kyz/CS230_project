"""Architectural guarantees shared by the five-minute comparison arms."""
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_attention_regression.model import build_model as build_stint_model
from experiments.stints_five_minute_windows.model import VARIANTS, build_model, load_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        rng = np.random.default_rng(42)
        self.values = dict(
            home=rng.normal(size=(4, 5, 7)).astype(np.float32),
            away=rng.normal(size=(4, 5, 7)).astype(np.float32),
            context=np.array([[.4, .2], [-.6, .5], [.1, .7], [-.2, .8]], np.float32))
        self.config = dict(feature_count=7, encoder_hidden_dim=8, embedding_dim=8,
                           attention_heads=2, ffn_hidden_dim=16, dropout=0.0,
                           home_advantage_init=.7, use_context=True)

    def test_original_attention_arm_is_exact_existing_architecture(self):
        original = build_stint_model(**self.config)
        current = build_model("attention", **self.config)
        self.assertEqual(original.to_json(), current.to_json())
        current.set_weights(original.get_weights())
        np.testing.assert_allclose(current(self.values, training=False),
                                   original(self.values, training=False), rtol=0, atol=0)

    def test_player_order_and_team_reversal_for_every_variant(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                model.get_layer("starting_context").coefficients.assign([.3, -.2, .15])
                if variant == "attention_residual":
                    model.get_layer("attention_residual").gate.assign(.4)
                expected = model(self.values, training=False).numpy()
                shuffled = dict(self.values,
                    home=self.values["home"][:, [4, 1, 3, 0, 2]],
                    away=self.values["away"][:, [2, 0, 4, 3, 1]])
                np.testing.assert_allclose(model(shuffled, training=False), expected,
                                           rtol=1e-5, atol=1e-5)
                context = self.values["context"].copy()
                context[:, 0] *= -1
                swapped = dict(home=self.values["away"], away=self.values["home"], context=context)
                np.testing.assert_allclose(expected + model(swapped, training=False).numpy(),
                                           1.4, rtol=1e-5, atol=1e-5)

    def test_zero_gated_residual_starts_at_linear_prediction_and_can_learn(self):
        baseline = build_model("linear", **self.config)
        residual = build_model("attention_residual", **self.config)
        residual.get_layer("linear_readout").set_weights(baseline.get_layer("linear_readout").get_weights())
        np.testing.assert_allclose(residual(self.values, training=False),
                                   baseline(self.values, training=False), rtol=0, atol=0)
        gate = residual.get_layer("attention_residual").gate
        encoder_kernel = residual.get_layer("player_encoder").network.layers[0].kernel
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(residual(self.values, training=False) - 2.))
        gate_gradient, encoder_gradient = tape.gradient(loss, [gate, encoder_kernel])
        self.assertGreater(float(tf.abs(gate_gradient)), 1e-8)
        np.testing.assert_array_equal(encoder_gradient.numpy(), 0.)
        gate.assign(.2)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(residual(self.values, training=False) - 2.))
        encoder_gradient = tape.gradient(loss, encoder_kernel)
        self.assertGreater(float(tf.reduce_max(tf.abs(encoder_gradient))), 1e-8)

    def test_saved_model_roundtrip_for_every_variant(self):
        with tempfile.TemporaryDirectory() as temporary:
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    model = build_model(variant, **self.config)
                    if variant == "attention_residual":
                        model.get_layer("attention_residual").gate.assign(.4)
                    expected = model(self.values, training=False).numpy()
                    path = Path(temporary) / f"{variant}.keras"
                    model.save(path)
                    restored = load_model(path)
                    np.testing.assert_allclose(restored(self.values, training=False),
                                               expected, rtol=1e-6, atol=1e-6)
                    self.assertEqual(restored.count_params(), model.count_params())

    def test_gradient_paths_for_every_variant(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                with tf.GradientTape() as tape:
                    loss = tf.reduce_mean(tf.square(model(self.values, training=True) - 2.))
                gradients = tape.gradient(loss, model.trainable_weights)
                self.assertTrue(all(g is not None for g in gradients))
                self.assertTrue(all(np.isfinite(g.numpy()).all() for g in gradients))

    def test_without_context_accepts_only_the_two_lineups(self):
        values = {key: self.values[key] for key in ("home", "away")}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **(self.config | dict(use_context=False)))
                self.assertEqual(model(values, training=False).shape, (4, 1))

    def test_invalid_variant_and_dimensions_are_rejected(self):
        for config in [dict(variant="unknown"), dict(feature_count=True),
                       dict(embedding_dim=31), dict(attention_heads=0),
                       dict(dropout=float("nan")), dict(use_context=1)]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_model(**config)


if __name__ == "__main__":
    unittest.main()
