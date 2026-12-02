"""Numerical checks for the ridge and co-play model builders."""

import unittest

import keras
import numpy as np

from nba_lineup_demo.models.attention import CoplayAttentionBlock
from nba_lineup_demo.models.coplay import (
    build_coplay_attention,
    build_ridge_coplay_attention,
    inspect_attention,
)
from nba_lineup_demo.models.ridge import (
    CORE_INPUTS,
    build_ridge,
    crossfit_ridge,
    fit_probability_scale,
    fit_ridge,
    roster_difference,
)


def game_inputs():
    """Two identical roster layouts with a substitution and unequal padding."""
    rng = np.random.default_rng(13)
    width = 7
    batch_size = 2
    home_exposure = np.array([4, 4, 4, 4, 1, 3, 0], dtype=np.float32)
    away_exposure = np.array([4, 4, 4, 4, 4, 0, 0], dtype=np.float32)
    home = rng.normal(size=(batch_size, width, 507)).astype(np.float32)
    away = rng.normal(size=(batch_size, width, 507)).astype(np.float32)
    home[:, home_exposure == 0] = 0
    away[:, away_exposure == 0] = 0
    home_coplay = np.zeros((batch_size, width, width), dtype=np.float32)
    away_coplay = np.zeros_like(home_coplay)
    cross_coplay = np.zeros_like(home_coplay)
    away_slots = np.arange(5)
    for home_slots, seconds in (([0, 1, 2, 3, 4], 1), ([0, 1, 2, 3, 5], 3)):
        home_coplay[:, home_slots, np.asarray(home_slots)[:, None]] += seconds
        away_coplay[:, :5, :5] += seconds
        cross_coplay[:, np.asarray(home_slots)[:, None], away_slots] += seconds

    return {
        "home": home,
        "away": away,
        "home_weights": np.broadcast_to(home_exposure / home_exposure.sum(), (batch_size, width)),
        "away_weights": np.broadcast_to(away_exposure / away_exposure.sum(), (batch_size, width)),
        "home_coplay": home_coplay,
        "away_coplay": away_coplay,
        "cross_coplay": cross_coplay,
    }


class RidgeTest(unittest.TestCase):
    def test_weighted_design_and_frozen_output(self):
        inputs = game_inputs()
        core = {name: inputs[name] for name in CORE_INPUTS}
        designs = roster_difference(core)
        expected = np.sum(core["home"].astype(np.float64) * core["home_weights"][..., None], axis=1)
        expected -= np.sum(core["away"].astype(np.float64) * core["away_weights"][..., None], axis=1)
        np.testing.assert_allclose(designs, expected, atol=1e-14, rtol=0)

        coefficients = np.arange(507) / 507
        intercept = 1.25
        model = build_ridge(7, coefficients, intercept, scale=0.4)
        outputs = model(core, training=False)
        margins = expected @ coefficients[:, None] + intercept
        np.testing.assert_allclose(outputs["margin"], margins, atol=1e-12, rtol=0)
        np.testing.assert_allclose(outputs["logit"], 0.4 * margins, atol=1e-12, rtol=0)
        self.assertEqual(model.trainable_weights, [])

    def test_centered_solve_matches_unpenalized_intercept_equations(self):
        design = np.array([[1, 6], [3, 1], [4, 4], [7, 2]], dtype=np.float64)
        margins = np.array([-3, 4, 2, 10], dtype=np.float64)
        augmented = np.column_stack((design, np.ones(len(design))))
        penalty = np.diag([0.1, 0.1, 0])
        expected = np.linalg.solve(
            augmented.T @ augmented / len(design) + penalty,
            augmented.T @ margins / len(design),
        )
        coefficients, intercept = fit_ridge(design, margins)
        self.assertEqual(coefficients.dtype, np.float64)
        np.testing.assert_allclose(np.r_[coefficients, intercept], expected, atol=1e-12, rtol=0)

    def test_crossfit_scores_held_out_games_and_calibrates_positive_scale(self):
        design = np.arange(-5, 5, dtype=np.float64)[:, None]
        margins = np.array([-10, -8, -6, 3, -2, -1, 3, -2, 7, 9], dtype=np.float64)
        out_of_fold, folds = crossfit_ridge(design, margins, seed=42)
        repeated, repeated_folds = crossfit_ridge(design, margins, seed=42)
        np.testing.assert_array_equal(repeated_folds, folds)
        np.testing.assert_array_equal(repeated, out_of_fold)
        np.testing.assert_array_equal(np.bincount(folds), np.full(5, 2))
        for fold in range(5):
            held_out = folds == fold
            coefficients, intercept = fit_ridge(design[~held_out], margins[~held_out])
            np.testing.assert_allclose(out_of_fold[held_out], design[held_out] @ coefficients + intercept)

        winners = margins > 0
        scale = fit_probability_scale(out_of_fold, winners)
        probability = 1 / (1 + np.exp(-scale * out_of_fold))
        self.assertGreater(scale, 0)
        self.assertAlmostEqual(np.mean(out_of_fold * (probability - winners)), 0, places=12)


class CoplayTest(unittest.TestCase):
    def test_teammate_probability_penalty_counts_only_rows_with_multiple_keys(self):
        inputs = game_inputs()
        ridge = build_ridge(7, np.zeros(507), intercept=0, scale=1)
        fit, model = build_ridge_coplay_attention(7, ridge, teammate_row_l2=.05)
        inputs["away_coplay"] *= np.eye(7, dtype=np.float32)
        training = {**inputs, "ridge_offset": np.zeros((2, 1), dtype=np.float64)}
        fit(training, training=True)
        self.assertEqual(len(fit.losses), 1)
        penalty = float(fit.losses[0])
        home = inspect_attention(model, inputs)["home_teammate"]
        weights = np.asarray(home["attention_weights"]).transpose(0, 2, 1, 3)
        eligible = np.asarray(home["pair_mask"]).sum(axis=-1) >= 2
        expected = .05 * np.square(weights[eligible]).sum(axis=-1).mean()
        self.assertAlmostEqual(penalty, expected, places=6)

        inputs["home_coplay"] *= np.eye(7, dtype=np.float32)
        fit(training, training=True)
        self.assertEqual(float(fit.losses[0]), 0.)

    def test_teammate_overlap_blend_matches_masked_time_shares(self):
        inputs = game_inputs()
        ridge = build_ridge(7, np.ones(507), intercept=0, scale=1)
        _, model = build_ridge_coplay_attention(7, ridge, teammate_overlap_fraction=.10)
        backbone = model.get_layer("coplay_backbone")
        self.assertEqual(backbone.opponent.overlap_weight_fraction, 0.)
        self.assertEqual(backbone.get_config()["teammate_overlap_fraction"], .10)
        outputs = inspect_attention(model, inputs)
        for side in ("home", "away"):
            detail = outputs[f"{side}_teammate"]
            mask = np.asarray(detail["pair_mask"])[:, None]
            prior = np.asarray(detail["log_overlap_prior"])[:, None]
            logits = np.asarray(detail["scaled_dot_products"]) + prior
            soft = np.where(mask, np.exp(logits - logits.max(axis=-1, keepdims=True)), 0.)
            sums = soft.sum(axis=-1, keepdims=True)
            soft /= np.where(sums > 0, sums, 1.)
            seconds = inputs[f"{side}_coplay"]
            totals = seconds.sum(axis=-1, keepdims=True)
            share = seconds / np.where(totals > 0, totals, 1.)
            np.testing.assert_allclose(detail["attention_weights"], .9 * soft + .1 * share[:, None],
                                       rtol=1e-5, atol=1e-7)

    def test_pre_norm_only_changes_teammate_score_inputs(self):
        inputs = game_inputs()
        ridge = build_ridge(7, np.ones(507), intercept=0, scale=1)
        blocks = []
        for normalize in (False, True):
            keras.utils.set_random_seed(42)
            _, export = build_ridge_coplay_attention(7, ridge, normalize_teammate_score_inputs=normalize)
            backbone = export.get_layer("coplay_backbone")
            self.assertIsNone(backbone.opponent.score_input_norm)
            blocks.append(backbone.teammate)
        original, normalized = blocks
        self.assertIsNone(original.score_input_norm)
        states = backbone.projection(inputs["home"])
        active = inputs["home_weights"] > 0
        overlap = inputs["home_coplay"]
        _, details = normalized((states, states, overlap, active, active))
        z = normalized.score_input_norm(states)
        q = np.asarray(original.query_projection(z)).reshape(2, 7, 4, 8)
        k = np.asarray(original.key_projection(z)).reshape(2, 7, 4, 8)
        expected = np.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(8)
        np.testing.assert_allclose(details["scaled_dot_products"], expected, rtol=1e-5, atol=1e-6)

        # With a single eligible key, the two blocks must read the same values
        # and apply the same residual and feed-forward layers.
        self_only = overlap * np.eye(7, dtype=np.float32)
        args = (states, states, self_only, active, active)
        np.testing.assert_array_equal(normalized(args)[0], original(args)[0])

    def test_attention_block_zeroes_padded_query_states(self):
        block = CoplayAttentionBlock()
        states = np.ones((1, 2, 32), dtype=np.float32)
        overlap = np.array([[[1, 0], [0, 0]]], dtype=np.float32)
        active = np.array([[True, False]])
        output, diagnostics = block((states, states, overlap, active, active))
        self.assertTrue(np.isfinite(output).all())
        np.testing.assert_array_equal(output[:, 1], 0)
        np.testing.assert_array_equal(diagnostics["attention_weights"][:, :, 1], 0)

    def test_attention_mask_and_pre_dropout_weights(self):
        keras.utils.set_random_seed(42)
        inputs = game_inputs()
        fit, export = build_coplay_attention(7, home_bias=0.25)
        np.testing.assert_array_equal(fit(inputs, training=False), export(inputs, training=False)["logit"])
        diagnostics = inspect_attention(export, inputs)
        for name, overlap in (
            ("home_teammate", inputs["home_coplay"]),
            ("away_teammate", inputs["away_coplay"]),
            ("home_opponent", inputs["cross_coplay"]),
            ("away_opponent", inputs["cross_coplay"].transpose(0, 2, 1)),
        ):
            with self.subTest(direction=name):
                direction = diagnostics[name]
                weights = np.asarray(direction["attention_weights"])
                prior = np.asarray(direction["log_overlap_prior"])
                dots = np.asarray(direction["scaled_dot_products"])
                self.assertEqual(weights.shape, (2, 4, 7, 7))
                self.assertTrue(np.isfinite(weights).all())
                mask = overlap > 0
                np.testing.assert_array_equal(direction["pair_mask"], mask)
                np.testing.assert_array_equal(weights[~np.broadcast_to(mask[:, None], weights.shape)], 0)
                safe_sum = np.maximum(overlap.sum(axis=-1, keepdims=True), 1)
                np.testing.assert_allclose(np.exp(prior[mask]), (overlap / safe_sum)[mask], atol=1e-7)
                expected = np.where(mask[:, None], np.exp(dots + prior[:, None]), 0)
                total = expected.sum(axis=-1, keepdims=True)
                expected /= np.where(total > 0, total, 1)
                np.testing.assert_allclose(weights, expected, atol=1e-6, rtol=1e-6)

    def test_player_permutation_and_padding(self):
        keras.utils.set_random_seed(42)
        inputs = game_inputs()
        _, export = build_coplay_attention(7, home_bias=0)
        reference = export(inputs, training=False)["logit"]
        home = np.array([6, 4, 1, 0, 3, 5, 2])
        away = np.array([1, 6, 3, 0, 2, 4, 5])
        permuted = {
            "home": inputs["home"][:, home].copy(),
            "away": inputs["away"][:, away].copy(),
            "home_weights": inputs["home_weights"][:, home],
            "away_weights": inputs["away_weights"][:, away],
            "home_coplay": inputs["home_coplay"][:, home][:, :, home],
            "away_coplay": inputs["away_coplay"][:, away][:, :, away],
            "cross_coplay": inputs["cross_coplay"][:, home][:, :, away],
        }
        permuted["home"][permuted["home_weights"] == 0] = 100
        permuted["away"][permuted["away_weights"] == 0] = -100
        np.testing.assert_allclose(export(permuted, training=False)["logit"], reference, atol=1e-6, rtol=1e-6)

    def test_zero_correction_matches_both_assigned_and_full_training_ridge(self):
        keras.utils.set_random_seed(42)
        inputs = game_inputs()
        ridge = build_ridge(7, np.arange(507) / 507, intercept=1.25, scale=0.4)
        fit, export = build_ridge_coplay_attention(7, ridge)
        out_of_fold = np.array([[-4.75], [8.25]], dtype=np.float64)
        np.testing.assert_array_equal(fit({**inputs, "ridge_offset": out_of_fold}, training=True), out_of_fold)
        full_ridge = ridge({name: inputs[name] for name in CORE_INPUTS}, training=False)["logit"]
        outputs = export(inputs, training=False)
        np.testing.assert_array_equal(outputs["base_logit"], full_ridge)
        np.testing.assert_array_equal(outputs["correction_logit"], 0)
        np.testing.assert_array_equal(outputs["total_logit"], full_ridge)
        validation = fit({**inputs, "ridge_offset": np.asarray(full_ridge)}, training=False)
        np.testing.assert_array_equal(validation, full_ridge)
