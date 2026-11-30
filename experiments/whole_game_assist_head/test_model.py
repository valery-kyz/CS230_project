"""Verify that auxiliary supervision reaches only the intended attention projections."""

import unittest

import keras
import numpy as np
import tensorflow as tf

from nba_lineup_demo.models.coplay import build_ridge_coplay_attention, inspect_attention
from nba_lineup_demo.models.ridge import build_ridge
from .run import assist_loss, fit_view


class AssistHeadTest(unittest.TestCase):
    def test_probabilities_and_direct_gradients(self):
        keras.utils.set_random_seed(45)
        width = 3
        ridge = build_ridge(width, np.zeros(507), 0., 1.)
        fit, export = build_ridge_coplay_attention(width, ridge)
        joint = fit_view(fit)
        rng = np.random.default_rng(45)
        game = {side: rng.normal(size=(1, width, 507)).astype("float32") for side in ("home", "away")}
        for side in ("home", "away"):
            game[f"{side}_weights"] = np.array([[.6, .4, 0]], dtype="float32")
        for key in ("home_coplay", "away_coplay", "cross_coplay"):
            game[key] = np.array([[[3, 2, 0], [2, 2, 0], [0, 0, 0]]], dtype="float32")
        labels = np.zeros((1, 2, width, width), dtype="float32")
        labels[0, 0, 0, 1] = 2
        bb = export.get_layer("coplay_backbone")
        with tf.GradientTape() as tape:
            logits = joint({**game, "ridge_offset": np.zeros((1, 1))}, training=False)["assist"]
            loss = assist_loss(labels, logits)
        q, k, v, encoder, opponent = tape.gradient(loss, [bb.teammate.query_projection.kernel,
            bb.teammate.key_projection.kernel, bb.teammate.value_projection.kernel, bb.projection.kernel,
            bb.opponent.query_projection.kernel])
        for grad in (q, k):
            self.assertGreater(np.linalg.norm(grad[:, :8]), 0.)
            np.testing.assert_array_equal(grad[:, 8:], 0.)
        self.assertGreater(np.linalg.norm(encoder), 0.)
        self.assertIsNone(v)
        self.assertIsNone(opponent)
        d = inspect_attention(export, game)
        for idx, side in enumerate(("home", "away")):
            probs = tf.nn.softmax(logits[:, idx], axis=-1)
            np.testing.assert_allclose(probs[:, :2], d[f"{side}_teammate"]["attention_weights"][:, 0, :2], atol=1e-6)
        self.assertAlmostEqual(float(loss), -np.log(d["home_teammate"]["attention_weights"][0, 0, 0, 1]), places=5)
        self.assertEqual(float(assist_loss(np.zeros_like(labels), logits)), 0.)
