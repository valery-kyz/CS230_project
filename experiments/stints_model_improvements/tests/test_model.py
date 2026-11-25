"""Architectural invariants for controlled identity and context comparisons."""
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np
import tensorflow as tf

from experiments.stints_model_improvements.model import build_model, VARIANTS
from experiments.stints_outcome_labels.model import build_model as build_previous


class ModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.config = dict(num_players=18, feature_count=3, player_embedding_dim=2,
                           encoder_hidden_dim=7, pooled_dim=4, scorer_hidden_dim=5, context_dim=6)
        random = np.random.default_rng(13)
        self.features = dict(
            home_stats=random.normal(size=(3, 5, 3)).astype(np.float32),
            away_stats=random.normal(size=(3, 5, 3)).astype(np.float32),
            home_ids=np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [0, 3, 4, 5, 6]], np.int32),
            away_ids=np.array([[6, 7, 8, 9, 10], [1, 2, 3, 4, 5], [7, 8, 9, 10, 0]], np.int32),
            minutes=np.array([[1.], [2.], [4.]], np.float32),
            context=random.normal(size=(3, 6)).astype(np.float32))

    def inputs(self, model, features=None):
        return {key: (self.features if features is None else features)[key] for key in model.input}

    def predict(self, model, features=None):
        return np.asarray(model(self.inputs(model, features), training=False))

    def test_plain_mlp_exactly_matches_previous_seeded_weights(self):
        kwargs = {key: value for key, value in self.config.items() if key != "context_dim"}
        keras.utils.set_random_seed(42)
        old = build_previous(**kwargs)
        keras.utils.set_random_seed(42)
        new = build_model(variant="mlp", **self.config)
        for expected, actual in zip(old.get_weights(), new.get_weights()):
            np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(self.predict(old), self.predict(new))
        keras.utils.set_random_seed(42)
        unregularized = build_model(variant="mlp", embedding_l2=0., **self.config)
        for expected, actual in zip(new.get_weights(), unregularized.get_weights()):
            np.testing.assert_array_equal(expected, actual)

    def test_each_variant_uses_only_required_inputs_and_serializes(self):
        expected_keys = dict(
            mlp={"home_stats", "away_stats", "home_ids", "away_ids", "minutes"},
            mlp_context={"home_stats", "away_stats", "home_ids", "away_ids", "minutes", "context"},
            context_only={"minutes", "context"}, additive={"home_ids", "away_ids", "minutes"},
            additive_context={"home_ids", "away_ids", "minutes", "context"})
        with tempfile.TemporaryDirectory() as temporary:
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    model = build_model(variant=variant, **self.config)
                    self.assertEqual(set(model.input), expected_keys[variant])
                    prediction = self.predict(model)
                    self.assertEqual(prediction.shape, (3, 1))
                    self.assertTrue(np.isfinite(prediction).all())
                    self.assertTrue(np.all((prediction > 0) & (prediction < 1)))
                    path = Path(temporary) / f"{variant}.keras"
                    model.save(path)
                    loaded = keras.models.load_model(path)
                    np.testing.assert_array_equal(prediction, self.predict(loaded))

    def test_all_lineup_models_are_permutation_invariant(self):
        permuted = dict(self.features)
        for side, order in (("home", [4, 2, 3, 1, 0]), ("away", [3, 0, 1, 4, 2])):
            permuted[f"{side}_stats"] = permuted[f"{side}_stats"][:, order]
            permuted[f"{side}_ids"] = permuted[f"{side}_ids"][:, order]
        for variant in ("mlp", "mlp_context", "additive", "additive_context"):
            model = build_model(variant=variant, **self.config)
            if variant.startswith("additive"):
                model.get_layer("player_effects").set_weights([np.linspace(-.2, .2, 18).reshape(-1, 1)])
            np.testing.assert_allclose(self.predict(model), self.predict(model, permuted), rtol=1e-6, atol=1e-7)

    def test_context_and_duration_actually_control_context_heads(self):
        for variant in ("context_only", "mlp_context"):
            with self.subTest(variant=variant):
                model = build_model(variant=variant, **self.config)
                head = model.get_layer("outcome_head")
                kernel, bias = head.get_layer("hidden").get_weights()
                kernel[:] = 0.
                bias[:] = 0.
                # Last six columns always contain context; choose its first feature.
                kernel[-6, 0] = 1.
                bias[0] = 2.
                head.get_layer("hidden").set_weights([kernel, bias])
                weight, offset = head.get_layer("outcome_score").get_weights()
                weight[:] = 0.
                weight[0] = 1.
                offset[:] = 0.
                head.get_layer("outcome_score").set_weights([weight, offset])
                changed = dict(self.features, context=np.zeros((3, 6), np.float32))
                reference = self.predict(model, changed)
                changed["context"][:, 0] = 1.
                self.assertTrue(np.all(self.predict(model, changed) > reference))
        model = build_model(variant="context_only", **self.config)
        head = model.get_layer("outcome_head")
        kernel, bias = head.get_layer("hidden").get_weights()
        kernel[:] = 0.
        bias[:] = 0.
        kernel[0, 0], kernel[1, 0] = 1., .5
        head.get_layer("hidden").set_weights([kernel, bias])
        weight, offset = head.get_layer("outcome_score").get_weights()
        weight[:] = 0.
        weight[0] = 1.
        offset[:] = 0.
        head.get_layer("outcome_score").set_weights([weight, offset])
        minutes = self.features["minutes"]
        expected = 1. / (1. + np.exp(-(minutes + .5 * np.log(minutes))))
        np.testing.assert_allclose(self.predict(model), expected, rtol=1e-6)

    def test_player_effects_are_shared_signed_and_scale_with_exposure(self):
        model = build_model(variant="additive", **self.config)
        table = np.arange(18, dtype=np.float32).reshape(-1, 1) / 100.
        table[0] = 999.
        model.get_layer("player_effects").set_weights([table])
        home = np.where(self.features["home_ids"] != 0, table[self.features["home_ids"], 0], 0).sum(axis=1)
        away = np.where(self.features["away_ids"] != 0, table[self.features["away_ids"], 0], 0).sum(axis=1)
        expected_logit = np.sqrt(self.features["minutes"][:, 0]) * (home - away)
        expected = 1. / (1. + np.exp(-expected_logit))
        np.testing.assert_allclose(self.predict(model)[:, 0], expected, rtol=1e-6)
        swapped = dict(self.features, home_ids=self.features["away_ids"], away_ids=self.features["home_ids"])
        np.testing.assert_allclose(self.predict(model, swapped), 1 - self.predict(model), rtol=1e-6)
        self.assertEqual(len(model.get_layer("player_effects")._inbound_nodes), 2)
        model.get_layer("exposure_logit").home_bias.assign([.3])
        expected = 1. / (1. + np.exp(-(expected_logit + .3)))
        np.testing.assert_allclose(self.predict(model)[:, 0], expected, rtol=1e-6)

    def test_unknown_mlp_id_is_zero_and_gradient_reaches_both_lineups(self):
        model = build_model(variant="mlp_context", **self.config)
        prediction = self.predict(model)
        table = model.get_layer("player_embeddings").get_weights()[0]
        table[0] = [999., -999.]
        model.get_layer("player_embeddings").set_weights([table])
        np.testing.assert_array_equal(prediction, self.predict(model))
        for variant in VARIANTS:
            model = build_model(variant=variant, **self.config)
            with tf.GradientTape() as tape:
                scores = model(self.inputs(model), training=True)
                objective = tf.reduce_mean(tf.square(scores - .8))
            gradients = tape.gradient(objective, model.trainable_weights)
            self.assertTrue(all(gradient is not None for gradient in gradients), variant)
            self.assertTrue(all(np.isfinite(tf.convert_to_tensor(gradient)).all() for gradient in gradients), variant)

    def test_additive_context_is_a_linear_effect_and_initial_baseline_is_neutral(self):
        model = build_model(variant="additive_context", **self.config)
        np.testing.assert_array_equal(self.predict(model), np.full((3, 1), .5, np.float32))
        weight = np.zeros((6, 1), np.float32)
        weight[0, 0] = .5
        model.get_layer("context_effect").set_weights([weight])
        expected = 1. / (1. + np.exp(-.5 * self.features["context"][:, 0]))
        np.testing.assert_allclose(self.predict(model)[:, 0], expected, rtol=1e-6)

    def test_invalid_configuration_and_metadata_are_rejected(self):
        for change in (dict(variant="unknown"), dict(context_dim=0), dict(embedding_l2=-1),
                       dict(additive_l2=True), dict(num_players=True), dict(feature_count=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_model(**(self.config | dict(variant="mlp_context") | change))
        for variant in VARIANTS:
            model = build_model(variant=variant, **self.config)
            with self.subTest(variant=variant), self.assertRaises(tf.errors.InvalidArgumentError):
                self.predict(model, dict(self.features, minutes=np.zeros((3, 1), np.float32)))
            if "context" in model.input:
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    self.predict(model, dict(self.features, context=np.full((3, 6), np.nan, np.float32)))


if __name__ == "__main__":
    unittest.main()
