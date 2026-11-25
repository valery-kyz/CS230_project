"""PMA slots, shared attention, and lineup/scoring symmetries."""
import io
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce.attention_network import StintAttention


class StintAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(123)

    def test_agreed_parameter_counts_and_output_dimensions(self):
        for pooling, parameters, scorer_width in (("mean", 62050, 128), ("pma", 95298, 512)):
            with self.subTest(pooling=pooling):
                model = StintAttention(pooling=pooling).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
                self.assertEqual(model.scorer[0].in_features, scorer_width)
                self.assertEqual(model(torch.randn(3, 5, 507), torch.randn(3, 5, 507)).shape, (3,))
                if pooling == "pma":
                    self.assertEqual(model.pma.queries.shape, (4, 32))
                    self.assertEqual(model.pma.queries.ndim, 2)

    def test_matching_seeds_share_identical_backbone_initialization(self):
        torch.manual_seed(42)
        mean = StintAttention(pooling="mean")
        torch.manual_seed(42)
        pma = StintAttention(pooling="pma")
        for name in ("encoder", "teammate_attention", "opponent_attention"):
            left, right = getattr(mean, name).state_dict(), getattr(pma, name).state_dict()
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

    def test_player_permutations_preserve_predictions(self):
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        for pooling in ("mean", "pma"):
            with self.subTest(pooling=pooling):
                model = StintAttention(feature_count=7, pooling=pooling).eval()
                expected = model(home, away)
                actual = model(home[:, [4, 1, 0, 3, 2]], away[:, [1, 3, 4, 0, 2]])
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_team_and_venue_swap_symmetry_and_identical_lineups(self):
        home, away = torch.randn(8, 5, 7), torch.randn(8, 5, 7)
        for pooling in ("mean", "pma"):
            with self.subTest(pooling=pooling):
                model = StintAttention(feature_count=7, pooling=pooling).eval()
                with torch.no_grad():
                    model.home_bias.fill_(.3)
                forward = model(home, away)
                reverse = model(away, home, venue_sign=-1)
                torch.testing.assert_close(reverse, -forward, rtol=0, atol=1e-7)
                torch.testing.assert_close(torch.sigmoid(forward) + torch.sigmoid(reverse), torch.ones(8))
                torch.testing.assert_close(model(home, home), torch.full((8,), .3))
                torch.testing.assert_close(model(home, home, venue_sign=0), torch.zeros(8))

    def test_soft_tie_bce_trains_queries_encoder_and_opponent_attention(self):
        model = StintAttention(feature_count=7, pooling="pma")
        logits = model(torch.randn(3, 5, 7), torch.randn(3, 5, 7))
        loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([0., .5, 1.]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        for parameter in (model.pma.queries, model.encoder[0].weight,
                          model.opponent_attention.attention.in_proj_weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertTrue((model.pma.queries.grad.abs().sum(dim=1) > 0).all().item())

    def test_four_pma_slots_are_separate_and_concatenated(self):
        model = StintAttention(feature_count=7, pooling="pma").eval()
        states = torch.randn(2, 5, 32)
        before = model.pool_team(states).reshape(2, 4, 32)
        self.assertEqual(model.pool_team(states).shape, (2, 128))
        self.assertGreater((before[:, 0] - before[:, 1]).abs().sum().item(), 0)
        with torch.no_grad():
            model.pma.queries[3, 0].add_(1.)
        after = model.pool_team(states).reshape(2, 4, 32)
        torch.testing.assert_close(after[:, :3], before[:, :3], rtol=0, atol=0)
        self.assertGreater((after[:, 3] - before[:, 3]).abs().sum().item(), 0)
        permuted = model.pool_team(states[:, [3, 0, 4, 2, 1]])
        torch.testing.assert_close(permuted, after.flatten(start_dim=1), rtol=1e-5, atol=1e-6)

    def test_checkpoint_restores_config_and_predictions(self):
        model = StintAttention(feature_count=7, pooling="pma", dropout=.2).eval()
        home, away = torch.randn(3, 5, 7), torch.randn(3, 5, 7)
        expected = model(home, away)
        checkpoint = io.BytesIO()
        torch.save(dict(model_config=model.config, state_dict=model.state_dict()), checkpoint)
        checkpoint.seek(0)
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        restored = StintAttention(**saved["model_config"]).eval()
        restored.load_state_dict(saved["state_dict"], strict=True)
        self.assertEqual(restored.config, model.config)
        torch.testing.assert_close(restored(home, away), expected, rtol=0, atol=0)

    def test_invalid_dimensions_inputs_and_context_are_rejected(self):
        for settings in ({"pooling": "max"}, {"query_count": 0}, {"query_count": True},
                         {"embedding_dim": 30}, {"dropout": float("nan")}, {"feature_count": True},
                         {"ffn_hidden_dim": 0}, {"head_hidden_dims": [64]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                StintAttention(**settings)
        model = StintAttention(feature_count=7)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 4, 7), torch.randn(2, 4, 7))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 5, 7), torch.randn(3, 5, 7))
        for venue in (2, True):
            with self.subTest(venue=venue), self.assertRaises(ValueError):
                model(torch.randn(2, 5, 7), torch.randn(2, 5, 7), venue_sign=venue)
        with self.assertRaises(TypeError):
            model(torch.randn(2, 5, 7), torch.randn(2, 5, 7), torch.zeros(2, 2))


if __name__ == "__main__":
    unittest.main()
