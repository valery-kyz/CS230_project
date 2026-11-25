import math
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_embedding_only.model import build_model as original_model
from experiments.stints_outcome_labels.train import configure_runtime
from experiments.stints_point_auxiliary.model import build_model, inference_model
from experiments.stints_point_auxiliary.trainer import auxiliary_terms, poisson_nll, PointTrainer


MODEL = dict(player_embedding_dim=2, encoder_hidden_dim=6, pooled_dim=4,
             scorer_hidden_dim=5, embedding_l2=0., context_dim=6)


class ObjectiveTests(unittest.TestCase):
    def tearDown(self):
        keras.backend.clear_session()

    def test_full_poisson_nll_includes_zeros_and_has_correct_gradients(self):
        count = tf.constant([[0., 3.], [2., 1.]])
        mean = tf.Variable([[2., 4.], [3., 1.]])
        with tf.GradientTape() as tape:
            loss = poisson_nll(count, mean)
            total = tf.reduce_sum(loss)
        expected = np.array([[2., 4.-3.*math.log(4.)+math.lgamma(4.)],
                             [3.-2.*math.log(3.)+math.lgamma(3.), 1.]])
        np.testing.assert_allclose(loss, expected, rtol=1e-6)
        np.testing.assert_allclose(tape.gradient(total, mean), 1.-count.numpy()/mean.numpy(), rtol=1e-6)

    def test_target_routing_and_combined_weight_are_exact(self):
        count = tf.constant([[0., 3.], [2., 1.]])
        for mode in ("baseline", "home", "away", "combined"):
            mean = tf.Variable([[2., 4.], [3., 1.]])
            with tf.GradientTape() as tape:
                h, a, auxiliary = auxiliary_terms(count, mean, mode)
                value = tf.reduce_sum(auxiliary)
            expected = {"baseline": np.zeros(2), "home": h, "away": a, "combined": (h+a)/2.}[mode]
            np.testing.assert_allclose(auxiliary, expected)
            gradient = tape.gradient(value, mean)
            if mode == "baseline":
                self.assertTrue(gradient is None or not np.any(gradient))
            else:
                multiplier = np.array({"home": [1., 0.], "away": [0., 1.], "combined": [.5, .5]}[mode])
                np.testing.assert_allclose(gradient, (1.-count.numpy()/mean.numpy())*multiplier, rtol=1e-6)

    def test_count_validation_rejects_negative_fractional_and_nonfinite_inputs(self):
        for count, mean in (([[.1, 1]], [[1., 1.]]), ([[-1., 1]], [[1., 1.]]),
                            ([[0., 1]], [[0., 1.]]), ([[0., 1]], [[np.nan, 1.]])):
            with self.subTest(count=count, mean=mean), self.assertRaises(tf.errors.InvalidArgumentError):
                poisson_nll(count, mean)

    def test_auxiliary_construction_preserves_original_probability_initialization(self):
        configure_runtime(42, 1)
        network, probability = build_model(11, **MODEL)
        weights = probability.get_weights()
        keras.backend.clear_session()
        configure_runtime(42, 1)
        original = original_model(11, use_context=True, **MODEL)
        for before, after in zip(weights, original.get_weights()):
            np.testing.assert_array_equal(before, after)
        self.assertEqual(len(weights), len(original.get_weights()))
        self.assertEqual({x.name for x in network.inputs}, {"home_ids", "away_ids", "minutes", "context"})

    def test_point_loss_updates_shared_player_representation(self):
        configure_runtime(42, 1)
        network, probability = build_model(11, **MODEL)
        features = dict(home_ids=np.array([[1, 2, 3, 4, 5]], np.int32),
                        away_ids=np.array([[6, 7, 8, 9, 10]], np.int32),
                        minutes=np.array([[2.]], np.float32), context=np.zeros((1, 6), np.float32))
        for mode in ("home", "away", "combined"):
            with tf.GradientTape() as tape:
                output = network(features)
                _, _, loss = auxiliary_terms([[10., 0.]], output["points"], mode)
                total = tf.reduce_sum(loss)
            gradient = tape.gradient(total, network.get_layer("player_embeddings").embeddings)
            self.assertGreater(np.linalg.norm(tf.convert_to_tensor(gradient)), 0.)
        rates = keras.Model(network.inputs, [network.get_layer("home_rate_head").output,
                                            network.get_layer("away_rate_head").output])(features)
        expected = np.concatenate([np.asarray(rate) for rate in rates], axis=1)*features["minutes"]
        np.testing.assert_allclose(network(features)["points"], expected, rtol=1e-6)
        np.testing.assert_allclose(inference_model(network)(features), probability(features), rtol=1e-7)

    def test_outcomes_must_agree_with_point_labels(self):
        network, _ = build_model(11, **MODEL)
        trainer = PointTrainer(network, "home", .1)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            trainer._terms(dict(points=tf.constant([[3., 1.]]), outcome=tf.constant([[0.]])),
                           dict(outcome=tf.constant([[.6]]), points=tf.constant([[2., 2.]])))


if __name__ == "__main__":
    unittest.main()
