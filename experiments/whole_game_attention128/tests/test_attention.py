from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_outcome_labels.train import configure_runtime
from experiments.whole_game_player_vectors import data
from experiments.whole_game_player_vectors.tests.fixture import make_data
from experiments.whole_game_attention128 import model, train


SMALL = dict(state_dim=8, encoder_hidden_dim=8, head_hidden_dim=8, head_second_dim=4,
             attention_heads=2, ffn_dim=16, dropout=0., attention_dropout=0.)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = make_data(self.root/"inputs")
        self.cache = data.load_cache(self.directory)
        self.features = {key:value[:2].copy() for key,value in self.cache["splits"]["train"].features.items()
                         if key != "minutes"}

    def tearDown(self):
        keras.backend.clear_session()

    def test_attention_prior_is_exact_minutes_and_excludes_zero_keys(self):
        layer = model.MinuteAttention(width=4, heads=2, dropout=0.)
        queries, keys = tf.zeros((1, 2, 4)), tf.zeros((1, 3, 4))
        weights, query_weights = tf.constant([[3., 1., 0.]]), tf.ones((1, 2))
        layer([queries, keys, query_weights, weights])
        probabilities = layer.probabilities(queries, keys, weights).numpy()
        np.testing.assert_allclose(probabilities, np.broadcast_to([.75, .25, 0.], (1, 2, 2, 3)), atol=1e-7)
        np.testing.assert_allclose(layer.probabilities(queries, keys, weights*60.), probabilities, atol=1e-7)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            layer([queries, keys, query_weights, tf.zeros_like(weights)])

    def test_cross_attention_reads_opponent_states_and_masks_padded_queries(self):
        configure_runtime(42, 1)
        block = model.AttentionBlock(width=8, heads=2, ffn_width=16, dropout=0.)
        queries = tf.constant(np.random.default_rng(1).normal(size=(1, 3, 8)), tf.float32)
        keys = tf.Variable(np.random.default_rng(2).normal(size=(1, 4, 8)), dtype=tf.float32)
        qw, kw = tf.constant([[.7, .3, 0.]]), tf.constant([[.5, .3, .2, 0.]])
        with tf.GradientTape() as tape:
            output = block([queries, keys, qw, kw])
            loss = tf.reduce_sum(output[..., 0])
        gradient = tape.gradient(loss, keys).numpy()
        self.assertGreater(np.linalg.norm(gradient[:, :3]), 0.)
        np.testing.assert_array_equal(gradient[:, -1], 0.)
        np.testing.assert_array_equal(output.numpy()[:, -1], 0.)

    def test_roster_order_padding_minute_scale_and_serialization_for_each_architecture(self):
        for architecture in ("mlp", "set", "cross"):
            with self.subTest(architecture=architecture):
                keras.backend.clear_session()
                configure_runtime(42, 1)
                network = model.build_model(13, 7, architecture=architecture, **SMALL)
                before = network(self.features, training=False).numpy()
                order_home, order_away = [6, 0, 2, 4, 1, 5, 3], [1, 3, 5, 0, 2, 4, 6]
                changed = {key:value[:, order_home if key.startswith("home") else order_away] for key,value in self.features.items()}
                np.testing.assert_allclose(network(changed, training=False), before, atol=2e-6, rtol=1e-5)
                changed = {key:value.copy() for key,value in self.features.items()}
                for side in ("home", "away"):
                    changed[f"{side}_stats"][:, -1] = np.nan
                    changed[f"{side}_ids"][:, -1] = 1
                    changed[f"{side}_weights"] *= 60.
                np.testing.assert_allclose(network(changed, training=False), before, atol=2e-6, rtol=1e-5)
                path = self.root/f"{architecture}.keras"
                network.save(path)
                restored = keras.models.load_model(path)
                np.testing.assert_allclose(restored(self.features, training=False), before, atol=1e-6, rtol=1e-5)
                self.assertEqual(network.get_layer("player_embeddings").get_weights()[0].shape, (13, 128))
                self.assertEqual(network.get_layer("player_encoder").layers[0].kernel.shape[0], 636)
                self.assertEqual(set(tensor.name for tensor in network.inputs), train.INPUT_NAMES)

    def test_128d_common_parameters_are_matched_across_architectures(self):
        hashes = []
        for architecture in ("mlp", "set", "cross"):
            keras.backend.clear_session()
            configure_runtime(42, 1)
            network = model.build_model(13, 7, architecture=architecture, **SMALL)
            hashes.append(train.component_hashes(network))
        self.assertEqual(hashes[0], hashes[1])
        self.assertEqual(hashes[1], hashes[2])

    def test_minute_shares_are_features_and_affect_predictions(self):
        configure_runtime(42, 1)
        network = model.build_model(13, 7, architecture="cross", **SMALL)
        changed = {key:value.copy() for key,value in self.features.items()}
        changed["home_weights"][:, [0, 4]] = changed["home_weights"][:, [4, 0]]
        self.assertGreater(float(np.max(np.abs(network(changed)-network(self.features)))), 1e-7)
        layer = model.MinuteFeatures()
        output = layer([tf.zeros((1, 3, 2)), tf.zeros((1, 3, 4)), tf.constant([[3., 1., 0.]])])
        np.testing.assert_allclose(output.numpy()[..., -1], [[.75, .25, 0.]])


if __name__ == "__main__":
    unittest.main()
