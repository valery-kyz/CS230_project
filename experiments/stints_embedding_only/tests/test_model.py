"""Behavioral checks for the identity-only shared MLP."""
import inspect
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_embedding_only.model import build_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(43)
        self.inputs = dict(home_ids=np.array([[1, 2, 3, 4, 5]], np.int32),
                           away_ids=np.array([[6, 7, 8, 9, 10]], np.int32),
                           minutes=np.array([[2.]], np.float32))

    def controlled_model(self, **kwargs):
        model = build_model(12, player_embedding_dim=2, encoder_hidden_dim=3,
                            pooled_dim=2, scorer_hidden_dim=4, embedding_l2=0., **kwargs)
        model.get_layer("player_embeddings").set_weights([
            np.arange(24, dtype=np.float32).reshape(12, 2) / 24.])
        encoder = model.get_layer("player_encoder")
        for layer in encoder.layers:
            kernel, bias = layer.get_weights()
            layer.set_weights([np.full_like(kernel, .25), np.full_like(bias, .1)])
        hidden, output = model.get_layer("outcome_head").layers
        kernel, bias = hidden.get_weights()
        kernel[:] = 0.
        kernel[:2] = .2
        if kwargs.get("use_context"):
            kernel[-6:] = .1
        hidden.set_weights([kernel, np.full_like(bias, .1)])
        kernel, bias = output.get_weights()
        output.set_weights([np.full_like(kernel, .3), np.zeros_like(bias)])
        return model

    def test_inputs_and_shared_layers_exclude_fixed_statistics(self):
        model = build_model(12)
        self.assertEqual({value.name for value in model.inputs}, set(self.inputs))
        self.assertNotIn("feature_count", inspect.signature(build_model).parameters)
        self.assertEqual(tuple(model.get_layer("player_encoder").layers[0].kernel.shape), (8, 64))
        for name in ("player_embeddings", "player_encoder", "team_pooling"):
            self.assertEqual(len(model.get_layer(name)._inbound_nodes), 2)
        score = model(self.inputs, training=False).numpy()
        self.assertEqual(score.shape, (1, 1))
        self.assertTrue(np.all((score > 0.) & (score < 1.)))

    def test_lineup_order_does_not_change_predictions(self):
        model = build_model(12)
        permuted = dict(self.inputs, home_ids=self.inputs["home_ids"][:, [3, 0, 4, 1, 2]],
                        away_ids=self.inputs["away_ids"][:, ::-1])
        np.testing.assert_allclose(model(self.inputs), model(permuted), atol=1e-7)

    def test_identity_changes_prediction_and_receives_task_gradients(self):
        model = self.controlled_model()
        changed = dict(self.inputs, home_ids=np.array([[2, 3, 4, 5, 6]], np.int32))
        self.assertGreater(abs(float(model(self.inputs)[0, 0]) - float(model(changed)[0, 0])), 1e-5)
        weights = model.get_layer("player_embeddings").embeddings
        before = weights.numpy().copy()
        with tf.GradientTape() as tape:
            prediction = model(self.inputs, training=True)
            loss = keras.losses.binary_crossentropy(tf.zeros_like(prediction), prediction)
        gradient = tf.convert_to_tensor(tape.gradient(loss, weights)).numpy()
        self.assertGreater(np.linalg.norm(gradient[1:6]), 0.)
        np.testing.assert_array_equal(gradient[0], 0.)
        keras.optimizers.SGD(.1).apply_gradients([(tf.convert_to_tensor(gradient), weights)])
        self.assertGreater(np.linalg.norm(weights.numpy()[1:6] - before[1:6]), 0.)

    def test_unknown_embedding_is_masked(self):
        model = self.controlled_model()
        unknown = dict(self.inputs, home_ids=np.array([[0, 2, 3, 4, 5]], np.int32))
        original = model(unknown).numpy()
        layer = model.get_layer("player_embeddings")
        values = layer.get_weights()[0]
        values[0] = 10000.
        layer.set_weights([values])
        np.testing.assert_array_equal(model(unknown).numpy(), original)

    def test_round_trip_serialization(self):
        for use_context in (False, True):
            with self.subTest(use_context=use_context), tempfile.TemporaryDirectory() as directory:
                model = self.controlled_model(use_context=use_context)
                inputs = dict(self.inputs)
                if use_context:
                    inputs["context"] = np.full((1, 6), .2, np.float32)
                expected = model(inputs).numpy()
                path = Path(directory) / "model.keras"
                model.save(path)
                restored = keras.models.load_model(path, safe_mode=True)
                np.testing.assert_allclose(restored(inputs).numpy(), expected, atol=1e-7)
                self.assertEqual({value.name for value in restored.inputs}, set(inputs))

    def test_optional_context_affects_score_and_rejects_nonfinite_values(self):
        model = self.controlled_model(use_context=True)
        inputs = dict(self.inputs, context=np.zeros((1, 6), np.float32))
        baseline = model(inputs).numpy()
        inputs["context"][:] = 1.
        self.assertGreater(float(model(inputs)[0, 0]), float(baseline[0, 0]))
        inputs["context"][0, 0] = np.nan
        with self.assertRaises((tf.errors.InvalidArgumentError, ValueError)):
            model(inputs)

    def test_duration_requires_positive_finite_values(self):
        model = build_model(12)
        for value in (0., -1., np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises((tf.errors.InvalidArgumentError, ValueError)):
                model(dict(self.inputs, minutes=np.array([[value]], np.float32)))

    def test_invalid_configuration(self):
        for kwargs in ({"num_players": 0}, {"player_embedding_dim": True},
                       {"embedding_l2": -1.}, {"embedding_l2": np.inf}, {"use_context": 1}):
            options = dict(num_players=12)
            options.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_model(**options)


if __name__ == "__main__":
    unittest.main()
