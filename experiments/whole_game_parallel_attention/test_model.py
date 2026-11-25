"""Protect the two independent routes and the fixed player-level merge."""

import unittest

import keras
import numpy as np

from nba_lineup_demo.models.coplay import build_coplay_attention

from .model import build_parallel_attention


class ParallelAttentionTest(unittest.TestCase):
    def test_roster_routes_and_parameter_count(self):
        keras.utils.set_random_seed(42)
        fit, export = build_parallel_attention(3)
        keras.utils.set_random_seed(42)
        reference, _ = build_coplay_attention(3, home_bias=0.0)
        self.assertEqual(fit.count_params(), reference.count_params())
        for actual, expected in zip(fit.get_weights(), reference.get_weights(), strict=True):
            np.testing.assert_array_equal(actual, expected)

        rng = np.random.default_rng(42)
        inputs = {
            "home": rng.normal(size=(1, 3, 507)).astype(np.float32),
            "away": rng.normal(size=(1, 3, 507)).astype(np.float32),
            "home_weights": np.array([[0.5, 0.3, 0.2]], dtype=np.float32),
            "away_weights": np.array([[0.4, 0.4, 0.2]], dtype=np.float32),
            "home_coplay": np.ones((1, 3, 3), dtype=np.float32),
            "away_coplay": np.ones((1, 3, 3), dtype=np.float32),
            "cross_coplay": np.ones((1, 3, 3), dtype=np.float32),
        }
        backbone = export.get_layer("coplay_backbone")
        baseline = backbone(inputs, training=False, include_diagnostics=True)
        for changed_key, unaffected in (("home_coplay", "opponent"), ("cross_coplay", "teammate")):
            changed = inputs[changed_key].copy()
            changed[0, 0, 1] = 7.0
            updated = backbone({**inputs, changed_key: changed}, training=False, include_diagnostics=True)
            for side in ("home", "away"):
                branch = f"{side}_{unaffected}"
                for field in baseline[branch]:
                    np.testing.assert_array_equal(updated[branch][field], baseline[branch][field])
            self.assertFalse(np.allclose(updated["home_pooled"], baseline["home_pooled"]))

        home, away = (backbone.projection(inputs[side]) for side in ("home", "away"))
        active = np.ones((1, 3), dtype=bool)
        teammates, _ = backbone.teammate((home, home, inputs["home_coplay"], active, active), training=False)
        opponents, _ = backbone.opponent((home, away, inputs["cross_coplay"], active, active), training=False)
        expected = np.sum(0.5 * (teammates + opponents) * inputs["home_weights"][..., None], axis=1)
        np.testing.assert_allclose(baseline["home_pooled"], expected, rtol=0, atol=1e-7)
