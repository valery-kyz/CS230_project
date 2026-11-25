"""Linear-baseline structure, invariance, and soft-label optimization checks."""
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce.linear_model import StintLinear


class StintLinearTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    @staticmethod
    def nonzero_model(feature_count=7):
        model = StintLinear(feature_count).double()
        with torch.no_grad():
            model.weight.copy_(torch.linspace(-.4, .6, feature_count, dtype=torch.float64))
            model.home_bias.fill_(.25)
        return model

    def test_default_model_has_508_zero_initialized_parameters(self):
        model = StintLinear()
        self.assertEqual(model.config, {"feature_count": 507})
        self.assertEqual(sum(p.numel() for p in model.parameters()), 508)
        self.assertEqual(set(dict(model.named_parameters())), {"weight", "home_bias"})
        self.assertEqual(model(torch.randn(3, 5, 507), torch.randn(3, 5, 507)).shape, (3,))
        torch.testing.assert_close(model.weight, torch.zeros(507))
        torch.testing.assert_close(model.home_bias, torch.tensor(0.))

    def test_forward_matches_additive_per_player_scores(self):
        model = self.nonzero_model()
        home, away = torch.randn(6, 5, 7, dtype=torch.float64), torch.randn(6, 5, 7, dtype=torch.float64)
        expected = (home @ model.weight).mean(1) - (away @ model.weight).mean(1) + model.home_bias
        torch.testing.assert_close(model(home, away), expected)
        difference = home.mean(1) - away.mean(1)
        torch.testing.assert_close(model.logits_from_difference(difference), expected)

    def test_feature_effects_are_linear_without_hidden_interactions(self):
        model = self.nonzero_model()
        a, b = torch.randn(5, 7, dtype=torch.float64), torch.randn(5, 7, dtype=torch.float64)
        combined = model.logits_from_difference(2*a - 3*b, venue_sign=0)
        separate = 2*model.logits_from_difference(a, venue_sign=0) - 3*model.logits_from_difference(b, venue_sign=0)
        torch.testing.assert_close(combined, separate)

    def test_player_order_does_not_change_predictions(self):
        model = self.nonzero_model()
        home, away = torch.randn(6, 5, 7, dtype=torch.float64), torch.randn(6, 5, 7, dtype=torch.float64)
        actual = model(home[:, [4, 1, 0, 3, 2]], away[:, [1, 3, 4, 0, 2]])
        torch.testing.assert_close(actual, model(home, away))

    def test_team_and_venue_swap_complements_expected_outcome(self):
        model = self.nonzero_model()
        home, away = torch.randn(6, 5, 7, dtype=torch.float64), torch.randn(6, 5, 7, dtype=torch.float64)
        forward = model(home, away)
        reverse = model(away, home, venue_sign=-1)
        torch.testing.assert_close(reverse, -forward)
        torch.testing.assert_close(torch.sigmoid(forward) + torch.sigmoid(reverse), torch.ones_like(forward))
        torch.testing.assert_close(model(home, home), model.home_bias.expand(6))

    def test_soft_label_bce_gradients_match_analytic_logistic_gradient(self):
        model = self.nonzero_model(feature_count=3)
        difference = torch.tensor([[1., 2., -1.], [0., -1., 2.], [-2., 1., .5]], dtype=torch.float64)
        target = torch.tensor([0., .5, 1.], dtype=torch.float64)
        logits = model.logits_from_difference(difference)
        residual = (torch.sigmoid(logits.detach()) - target) / len(target)
        expected_weight_gradient = difference.T @ residual
        expected_bias_gradient = residual.sum()
        loss = F.binary_cross_entropy_with_logits(logits, target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        torch.testing.assert_close(model.weight.grad, expected_weight_gradient)
        torch.testing.assert_close(model.home_bias.grad, expected_bias_gradient)
        self.assertGreater(model.weight.grad.abs().sum().item(), 0)

    def test_invalid_widths_shapes_and_context_are_rejected(self):
        for width in (0, -1, True, 1.5, "507"):
            with self.subTest(width=width), self.assertRaises(ValueError):
                StintLinear(width)
        model = StintLinear(feature_count=7)
        for home, away in ((torch.zeros(2, 4, 7), torch.zeros(2, 4, 7)),
                           (torch.zeros(2, 5, 7), torch.zeros(3, 5, 7)),
                           (torch.zeros(2, 5, 6), torch.zeros(2, 5, 6))):
            with self.assertRaises(ValueError):
                model(home, away)
        for difference in (torch.zeros(7), torch.zeros(2, 6), torch.zeros(2, 5, 7)):
            with self.assertRaises(ValueError):
                model.logits_from_difference(difference)
        with self.assertRaises(ValueError):
            model.logits_from_difference(torch.zeros(2, 7), venue_sign=2)
        with self.assertRaises(TypeError):
            model(torch.zeros(2, 5, 7), torch.zeros(2, 5, 7), torch.zeros(2, 2))


if __name__ == "__main__":
    unittest.main()
