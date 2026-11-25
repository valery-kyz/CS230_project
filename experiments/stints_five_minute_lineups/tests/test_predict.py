"""Conditional prediction includes every supplied on-court matchup."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_five_minute_windows.tests.test_predict import fixture
from experiments.stints_five_minute_windows.predict import build_inputs as build_matchup_inputs
from experiments.stints_five_minute_lineups.predict import TARGET, build_inputs, predict_window


def rotation():
    return [dict(home_players=[1, 2, 3, 4, 5], away_players=[6, 7, 8, 9, 10], duration_seconds=120),
            dict(home_players=[11, 2, 3, 4, 5], away_players=[6, 7, 8, 9, 10], duration_seconds=180)]


class PredictionTests(unittest.TestCase):
    def test_all_on_court_profiles_and_weights_use_saved_scaling(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, prepared, _ = fixture(Path(temporary))
            before = {path: path.read_bytes() for path in prepared.iterdir()}
            with patch("project.data_pipeline.features.fit_preprocessor", side_effect=AssertionError("Never refit")):
                values, details = build_inputs(prepared, raw, "2026-27", rotation(), 30, 25, 12)
            self.assertEqual(values["home"].shape, (1, 2, 5, 3))
            np.testing.assert_array_equal(values["duration_weights"], np.array([[.4, .6]], np.float32))
            np.testing.assert_array_equal(values["context"], np.array([[.25, .25]], np.float32))
            for index, segment in enumerate(rotation()):
                expected, _ = build_matchup_inputs(prepared, raw, "2026-27", segment["home_players"],
                                                   segment["away_players"], 30, 25, 12)
                np.testing.assert_array_equal(values["home"][:, index], expected["home"])
                np.testing.assert_array_equal(values["away"][:, index], expected["away"])
            self.assertEqual(details["schedule"][1]["home_players"][0], 11)
            self.assertIn(11, details["schedule"][1]["missing_previous_profile_ids"])
            self.assertEqual(float(values["home"][0, 0, 0, 1]), 1.)
            self.assertEqual(float(values["home"][0, 1, 0, 1]), 0.)
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)

    def test_saved_model_prediction_needs_only_provided_rotation_not_a_future_game(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, prepared, _ = fixture(root)
            from experiments.stints_five_minute_lineups.model import build_model
            network = build_model("linear", feature_count=3, dropout=0., home_advantage_init=.7)
            inner = network.get_layer("window_aggregation").segment_model
            inner.get_layer("linear_readout").player_score.kernel.assign([[1.], [0.], [0.]])
            inner.get_layer("starting_context").coefficients.assign([.2, -.1, .3])
            folder = root/"linear"
            folder.mkdir()
            checkpoint = folder/"best.keras"
            network.save(checkpoint)
            (folder/"config.json").write_text(json.dumps(dict(target=TARGET, data_dir=str(prepared))))
            values, _ = build_inputs(prepared, raw, "2026-27", rotation(), 30, 25, 12)
            expected = float(network(values, training=False).numpy()[0, 0])
            result = predict_window(checkpoint, prepared, raw, "2026-27", rotation(), 30, 25, 12)
            self.assertAlmostEqual(result["expected_home_minus_away_points_next_five_minutes"], expected)
            self.assertAlmostEqual(result["expected_home_minus_away_points_per_minute"], expected/5.)
            self.assertIn("provided rotation plan", result["interpretation"])
            self.assertNotIn("home_win_probability", result)

    def test_invalid_durations_and_inside_window_scores_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, prepared, _ = fixture(Path(temporary))
            bad = [[], [rotation()[0]],
                   [dict(rotation()[0], duration_seconds=0), dict(rotation()[1], duration_seconds=300)],
                   [dict(rotation()[0], duration_seconds=float("nan")), rotation()[1]],
                   [dict(rotation()[0], duration_seconds=-1), dict(rotation()[1], duration_seconds=301)],
                   [dict(rotation()[0], home_score=40), rotation()[1]],
                   [dict(rotation()[0], away_players=[1, 7, 8, 9, 10]), rotation()[1]]]
            for schedule in bad:
                with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                    build_inputs(prepared, raw, "2026-27", schedule, 30, 25, 12)


if __name__ == "__main__":
    unittest.main()
