"""Architectural invariants for the context-free stint model."""
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce.network import StintMLP


class StintMLPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_default_architecture_and_output_shape(self):
        model = StintMLP().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 44962)
        self.assertEqual(model.scorer[0].in_features, 128)
        self.assertEqual(model(torch.randn(3, 5, 507), torch.randn(3, 5, 507)).shape, (3,))

    def test_player_order_does_not_change_predictions(self):
        model = StintMLP(feature_count=7).eval()
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        expected = model(home, away)
        permuted = model(home[:, [4, 1, 0, 3, 2]], away[:, [1, 3, 4, 0, 2]])
        torch.testing.assert_close(permuted, expected, atol=1e-6, rtol=1e-5)

    def test_swapping_teams_and_venue_negates_logit(self):
        model = StintMLP(feature_count=7).eval()
        with torch.no_grad():
            model.home_bias.fill_(.3)
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        forward = model(home, away)
        reverse = model(away, home, venue_sign=-1)
        torch.testing.assert_close(reverse, -forward)
        torch.testing.assert_close(torch.sigmoid(forward) + torch.sigmoid(reverse), torch.ones(8))

    def test_identical_lineups_reduce_to_home_bias(self):
        model = StintMLP(feature_count=7).eval()
        with torch.no_grad():
            model.home_bias.fill_(.25)
        lineup = torch.randn(4, 5, 7)
        torch.testing.assert_close(model(lineup, lineup), torch.full((4,), .25))
        torch.testing.assert_close(model(lineup, lineup, venue_sign=0), torch.zeros(4))

    def test_soft_tie_targets_have_finite_gradients(self):
        model = StintMLP(feature_count=7, dropout=0)
        logits = model(torch.randn(3, 5, 7), torch.randn(3, 5, 7))
        targets = torch.tensor([0., .5, 1.])
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(), 0)
        tie_loss = F.binary_cross_entropy_with_logits(torch.tensor([0.]), torch.tensor([.5]))
        self.assertAlmostEqual(tie_loss.item(), torch.log(torch.tensor(2.)).item())

    def test_eval_disables_dropout(self):
        model = StintMLP(feature_count=7, dropout=.3).eval()
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        torch.testing.assert_close(model(home, away), model(home, away), rtol=0, atol=0)

    def test_reject_invalid_shapes_and_hyperparameters(self):
        model = StintMLP(feature_count=7)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 4, 7), torch.randn(2, 4, 7))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 5, 7), torch.randn(3, 5, 7))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 5, 7), torch.randn(2, 5, 7), venue_sign=2)
        with self.assertRaises(TypeError):
            model(torch.randn(2, 5, 7), torch.randn(2, 5, 7), torch.zeros(2, 2))
        for config in ({"dropout": float("nan")}, {"dropout": 1}, {"embedding_dim": 0},
                       {"feature_count": True}, {"head_hidden_dims": [32]}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                StintMLP(**config)


if __name__ == "__main__":
    unittest.main()
