"""Read the stored game and the saved hybrid's directional attention."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from nba_lineup_demo.data.prepare import prepare
from nba_lineup_demo.inspect import inspect_game
from nba_lineup_demo.train import train
from tests.fixtures import write_fixture


class InspectionTest(unittest.TestCase):
    def test_game_inputs_and_diagnostics(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prepare(write_fixture(root), root / "data")
            train(root / "data", root / "run", model="ridge_coplay_attention", epochs=1)
            result = inspect_game(root / "run", "ridge_coplay_attention", "0000000001")
            with self.assertRaisesRegex(ValueError, "not in this run"):
                inspect_game(root / "run", "coplay_attention", "0000000001")

        roster = result["home_roster"]
        self.assertEqual([row["player_id"] for row in roster], sorted(row["player_id"] for row in roster))
        self.assertEqual(result["selected_player"]["player_id"], roster[0]["player_id"])
        self.assertEqual(len(result["selected_player"]["after_normalization"]), 507)
        self.assertEqual(len(result["selected_player"]["cleaned_before_normalization"]), 507)
        self.assertAlmostEqual(sum(row["weight"] for row in roster), 1.0)
        np.testing.assert_allclose(
            np.diag(result["overlap_seconds"]["home_coplay"])[:len(roster)],
            [row["minutes"] * 60 for row in roster], atol=0.6, rtol=0,
        )
        self.assertEqual(len(result["attention"]["home_pooled"]), 32)
        for direction in ("home_teammate", "away_teammate", "home_opponent", "away_opponent"):
            details = result["attention"][direction]
            mask = np.asarray(details["pair_mask"])
            self.assertTrue(np.all(np.asarray(details["attention_weights"])[:, ~mask] == 0))
            prior = np.asarray(details["log_overlap_prior"], dtype=object)
            self.assertTrue(all(item is None for item in prior[~mask]))
            self.assertEqual(np.asarray(details["scaled_dot_products"]).shape[0], 4)
        prediction = result["prediction"]
        self.assertAlmostEqual(prediction["total_logit"], prediction["base_logit"] + prediction["correction_logit"])
