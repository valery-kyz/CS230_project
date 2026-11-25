"""Actual-matchup aggregation preserves the original model and durations."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_five_minute_lineups.model import VARIANTS, build_model, load_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(12)
        rng = np.random.default_rng(12)
        self.values = dict(home=rng.normal(size=(3, 4, 5, 7)).astype(np.float32),
                           away=rng.normal(size=(3, 4, 5, 7)).astype(np.float32),
                           duration_weights=np.array([[.2, .3, .5, 0], [.1, .1, .3, .5],
                                                      [1, 0, 0, 0]], np.float32),
                           context=np.array([[.4, .2], [-.6, .5], [.1, .7]], np.float32))
        self.config = dict(feature_count=7, encoder_hidden_dim=8, embedding_dim=8,
                           attention_heads=2, ffn_hidden_dim=16, dropout=0.,
                           home_advantage_init=.7, use_context=True)

    def test_every_segment_matches_the_shared_inner_model(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                inner = model.get_layer("window_aggregation").segment_model
                expected = np.zeros((3, 1), np.float32)
                for segment in range(4):
                    features = {key: self.values[key][:, segment] for key in ("home", "away")}
                    features["context"] = self.values["context"]
                    expected += self.values["duration_weights"][:, segment, None] * inner(features, training=False).numpy()
                np.testing.assert_allclose(model(self.values, training=False), expected, atol=2e-6, rtol=2e-6)
                self.assertEqual(model.count_params(), inner.count_params())

    def test_identical_matchup_can_be_split_or_merged_without_changing_prediction(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                one = {key: self.values[key][:, :1] for key in ("home", "away")}
                one.update(duration_weights=np.ones((3, 1), np.float32), context=self.values["context"])
                split = {key: np.repeat(one[key], 3, axis=1) for key in ("home", "away")}
                split.update(duration_weights=np.array([[.2, .3, .5]] * 3, np.float32), context=self.values["context"])
                np.testing.assert_allclose(model(one, training=False), model(split, training=False), atol=2e-6, rtol=2e-6)

    def test_player_and_segment_order_and_team_reversal(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                inner = model.get_layer("window_aggregation").segment_model
                inner.get_layer("starting_context").coefficients.assign([.3, -.2, .15])
                if variant == "attention_residual":
                    inner.get_layer("attention_residual").gate.assign(.4)
                expected = model(self.values, training=False).numpy()
                permuted = dict(self.values, home=self.values["home"][:, :, [4, 1, 3, 0, 2]],
                                away=self.values["away"][:, :, [2, 0, 4, 3, 1]])
                np.testing.assert_allclose(model(permuted, training=False), expected, atol=3e-6, rtol=3e-6)
                order = [2, 0, 3, 1]
                reordered = {key: self.values[key][:, order] for key in ("home", "away", "duration_weights")}
                reordered["context"] = self.values["context"]
                np.testing.assert_allclose(model(reordered, training=False), expected, atol=3e-6, rtol=3e-6)
                context = self.values["context"].copy()
                context[:, 0] *= -1
                swapped = dict(home=self.values["away"], away=self.values["home"],
                               duration_weights=self.values["duration_weights"], context=context)
                np.testing.assert_allclose(expected + model(swapped, training=False).numpy(), 1.4,
                                           atol=3e-6, rtol=3e-6)

    def test_padding_is_ignored_even_with_nonfinite_dummy_features(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **self.config)
                expected = model(self.values, training=False).numpy()
                modified = {key: value.copy() for key, value in self.values.items()}
                inactive = modified["duration_weights"] == 0
                modified["home"][inactive] = np.nan
                modified["away"][inactive] = np.inf
                np.testing.assert_allclose(model(modified, training=False), expected, atol=0, rtol=0)

    def test_inner_network_only_receives_positive_duration_segments(self):
        model = build_model("linear", **self.config)
        inner = model.get_layer("window_aggregation").segment_model
        with patch.object(inner, "call", wraps=inner.call) as calls:
            model(self.values, training=False)
        supplied = calls.call_args.args[0]
        self.assertEqual(supplied["home"].shape[0], int(np.count_nonzero(self.values["duration_weights"])))

    def test_dynamic_compiled_batches_and_segment_counts(self):
        model = build_model("linear_encoder", **self.config)
        signature = dict(home=tf.TensorSpec((None, None, 5, 7), tf.float32),
                         away=tf.TensorSpec((None, None, 5, 7), tf.float32),
                         context=tf.TensorSpec((None, 2), tf.float32),
                         duration_weights=tf.TensorSpec((None, None), tf.float32))
        compiled = tf.function(lambda values: model(values, training=False), input_signature=[signature])
        np.testing.assert_allclose(compiled(self.values), model(self.values, training=False), atol=2e-6, rtol=2e-6)
        single = {key: value[:1] for key, value in self.values.items()}
        for key in ("home", "away", "duration_weights"):
            single[key] = single[key][:, :3]
        np.testing.assert_allclose(compiled(single), model(single, training=False), atol=2e-6, rtol=2e-6)

    def test_saved_models_and_finite_gradients_for_all_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    model = build_model(variant, **self.config)
                    with tf.GradientTape() as tape:
                        loss = tf.reduce_mean(tf.square(model(self.values, training=True) - 2.))
                    gradients = tape.gradient(loss, model.trainable_weights)
                    self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
                    expected = model(self.values, training=False).numpy()
                    path = Path(temporary) / f"{variant}.keras"
                    model.save(path)
                    restored = load_model(path)
                    np.testing.assert_allclose(restored(self.values, training=False), expected, atol=1e-6, rtol=1e-6)
                    self.assertEqual(restored.count_params(), model.count_params())

    def test_zero_gate_opens_before_attention_encoder_gradients(self):
        model = build_model("attention_residual", **self.config)
        inner = model.get_layer("window_aggregation").segment_model
        gate = inner.get_layer("attention_residual").gate
        kernel = inner.get_layer("player_encoder").network.layers[0].kernel
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(model(self.values, training=True) - 2.))
        gate_gradient, kernel_gradient = tape.gradient(loss, [gate, kernel])
        self.assertGreater(float(tf.abs(gate_gradient)), 1e-8)
        np.testing.assert_array_equal(kernel_gradient.numpy(), 0.)
        gate.assign(.2)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(model(self.values, training=True) - 2.))
        gradient = tape.gradient(loss, kernel)
        self.assertGreater(float(tf.reduce_max(tf.abs(gradient))), 1e-8)

    def test_context_can_be_disabled(self):
        values = {key: value for key, value in self.values.items() if key != "context"}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, **(self.config | dict(use_context=False)))
                self.assertEqual(model(values, training=False).shape, (3, 1))


if __name__ == "__main__":
    unittest.main()
