"""Additive individual contributions and invariants for the player baseline."""
import io
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce.additive_network import StintAdditive
from experiments.stints_unfiltered_bce.network import StintMLP


class StintAdditiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_default_count_shape_and_manual_player_contributions(self):
        model = StintAdditive().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 34625)
        self.assertIsNone(model.player_head.bias)
        self.assertEqual(model.config, dict(feature_count=507, encoder_hidden_dim=64,
                                           embedding_dim=32, dropout=0.))
        home, away = torch.randn(3, 5, 507), torch.randn(3, 5, 507)
        with torch.no_grad():
            model.home_bias.fill_(.2)
        manual = sum(model.player_scores(home[:, i]) for i in range(5))/5
        manual -= sum(model.player_scores(away[:, i]) for i in range(5))/5
        torch.testing.assert_close(model(home, away), manual+.2)
        self.assertEqual(model.player_scores(home).shape, (3, 5))
        self.assertEqual(model(home, away).shape, (3,))

    def test_common_encoder_initialization_matches_pooled_mlp(self):
        torch.manual_seed(42)
        additive = StintAdditive()
        torch.manual_seed(42)
        pooled = StintMLP(dropout=0.)
        for key, value in additive.encoder.state_dict().items():
            torch.testing.assert_close(value, pooled.encoder.state_dict()[key], rtol=0, atol=0)

    def test_permutation_and_team_venue_symmetry(self):
        model = StintAdditive(feature_count=7).eval()
        with torch.no_grad():
            model.home_bias.fill_(.3)
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        score = model(home, away)
        torch.testing.assert_close(model(home[:, [4, 1, 3, 0, 2]], away[:, [2, 0, 4, 3, 1]]), score)
        torch.testing.assert_close(model(away, home, venue_sign=-1), -score)
        torch.testing.assert_close(model(home, home), torch.full((8,), .3))
        torch.testing.assert_close(model(home, home, venue_sign=0), torch.zeros(8))

    def test_substitution_effect_is_independent_of_other_players(self):
        model = StintAdditive(feature_count=7).eval()
        old, new = torch.randn(4, 7), torch.randn(4, 7)
        expected = (model.player_scores(new)-model.player_scores(old))/5
        effects = []
        for _ in range(2):
            home, away = torch.randn(4, 5, 7), torch.randn(4, 5, 7)
            home[:, 0] = old
            before = model(home, away)
            home[:, 0] = new
            effect = model(home, away)-before
            torch.testing.assert_close(effect, expected, atol=1e-7, rtol=1e-5)
            effects.append(effect)
            # The same player replacement on the away side has the opposite effect.
            away[:, 3] = old
            before = model(home, away)
            away[:, 3] = new
            torch.testing.assert_close(model(home, away)-before, -expected, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(*effects, atol=1e-7, rtol=1e-5)

    def test_soft_targets_update_all_player_layers_and_restore(self):
        model = StintAdditive(feature_count=7)
        home, away = torch.randn(6, 5, 7), torch.randn(6, 5, 7)
        target = torch.tensor([0., .5, 1., 0., .5, 1.])
        loss = F.binary_cross_entropy_with_logits(model(home, away), target)
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.encoder[2].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.player_head.weight.grad.abs().sum().item(), 0)
        saved = io.BytesIO()
        torch.save(dict(config=model.config, state_dict=model.state_dict()), saved)
        saved.seek(0)
        checkpoint = torch.load(saved, weights_only=True)
        restored = StintAdditive(**checkpoint["config"])
        restored.load_state_dict(checkpoint["state_dict"])
        torch.testing.assert_close(restored(home, away), model(home, away), rtol=0, atol=0)

    def test_invalid_configuration_inputs_and_context_rejected(self):
        for config in ({"feature_count": True}, {"feature_count": 0}, {"embedding_dim": 0},
                       {"encoder_hidden_dim": 1.5}, {"dropout": .1}, {"dropout": float("nan")},
                       {"dropout": False}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                StintAdditive(**config)
        model = StintAdditive(feature_count=7)
        home, away = torch.randn(2, 5, 7), torch.randn(2, 5, 7)
        for x, y in ((home[:, :4], away[:, :4]), (home, away[:1]), (home.int(), away.int()),
                     (home.double(), away)):
            with self.subTest(shapes=(x.shape, y.shape)), self.assertRaises(ValueError):
                model(x, y)
        for venue in (True, 2, float("nan")):
            with self.subTest(venue=venue), self.assertRaises(ValueError):
                model(home, away, venue_sign=venue)
        with self.assertRaises(TypeError):
            model(home, away, torch.zeros(2, 2))
        with self.assertRaises(ValueError):
            model.player_scores(torch.randn(3, 6))


if __name__ == "__main__":
    unittest.main()
