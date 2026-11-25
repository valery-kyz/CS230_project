"""One-state prediction uses prior profiles and immutable training scaling."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project.data_pipeline.features import fit_preprocessor, transform
from experiments.stints_five_minute_windows.predict import TARGET, build_inputs, predict_window


def fixture(root):
    raw, prepared = root / "raw", root / "prepared"
    (raw / "profiles").mkdir(parents=True)
    prepared.mkdir()
    rows = []
    for player in range(1, 11):
        if player != 10:
            rows.append(dict(season="2025-26", season_type="Regular Season", player_id=player,
                             skill=np.nan if player == 3 else float(player), unused=0.))
        # Neither current-season nor playoff statistics can substitute for a
        # missing prior regular-season profile.
        rows.append(dict(season="2026-27", season_type="Regular Season", player_id=player,
                         skill=1e6+player, unused=0.))
        rows.append(dict(season="2025-26", season_type="Playoffs", player_id=player,
                         skill=1e6+player, unused=0.))
    pd.DataFrame(rows).to_parquet(raw / "profiles/profiles.parquet", index=False)
    (raw / "profiles/feature_manifest.json").write_text(json.dumps(dict(feature_timing="same_season_final", features={})))
    names = ["skill", "has_season_profile", "season_stats_missing_fraction"]
    state = fit_preprocessor(np.array([[0., 1., 0.], [10., 1., 0.], [np.nan, 0., 1.]]),
                             names, binary_features=["has_season_profile"],
                             fixed_ranges={"season_stats_missing_fraction": 1.})
    (prepared / "preprocessing.json").write_text(json.dumps(state))
    (prepared / "feature_manifest.json").write_text(json.dumps(dict(
        feature_names=names, feature_count=3, source_feature_names=["skill", "unused"],
        missing_fraction_denominator=2, feature_timing="previous_season_regular_season_final",
        cleaning_version="profiles_v2")))
    (prepared / "build_report.json").write_text(json.dumps(dict(raw_dir=str(raw))))
    return raw, prepared, state


class PredictionTests(unittest.TestCase):
    def test_inputs_match_saved_scaling_and_keep_missing_players(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, prepared, state = fixture(Path(temporary))
            snapshots = {p: p.read_bytes() for p in prepared.iterdir()}
            with patch("project.data_pipeline.features.fit_preprocessor", side_effect=AssertionError("Never refit")):
                inputs, details = build_inputs(prepared, None, "2026-27", list(range(1,6)),
                    list(range(6,11)), 30, 25, 12)
            expected = np.column_stack([np.arange(1.,11.), np.ones(10), np.zeros(10)])
            expected[2] = [np.nan, 1., .5]
            expected[9] = [np.nan, 0., 1.]
            normalized = transform(expected.astype(np.float32), state)
            np.testing.assert_array_equal(inputs["home"], normalized[None, :5])
            np.testing.assert_array_equal(inputs["away"], normalized[None, 5:])
            np.testing.assert_array_equal(inputs["context"], np.array([[.25, .25]], np.float32))
            self.assertEqual(details["profile_season"], "2025-26")
            self.assertEqual(details["missing_previous_profile_ids"], [10])
            self.assertEqual(details["away_has_previous_profile"], [True, True, True, True, False])
            for path, content in snapshots.items():
                self.assertEqual(path.read_bytes(), content)

    def test_saved_model_prediction_is_margin_and_rate_without_a_future_game(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, prepared, _ = fixture(root)
            from experiments.stints_five_minute_windows.model import build_model
            network = build_model("linear", feature_count=3, dropout=0., home_advantage_init=.7)
            network.get_layer("linear_readout").player_score.kernel.assign([[1.], [0.], [0.]])
            network.get_layer("starting_context").coefficients.assign([.2, -.1, .3])
            folder = root / "linear"
            folder.mkdir()
            checkpoint = folder / "best.keras"
            network.save(checkpoint)
            (folder / "config.json").write_text(json.dumps(dict(target=TARGET, data_dir=str(prepared))))
            inputs, _ = build_inputs(prepared, raw, "2026-27", list(range(1,6)), list(range(6,11)), 30, 25, 12)
            expected = float(network(inputs, training=False).numpy()[0,0])
            result = predict_window(checkpoint, prepared, raw, "2026-27", list(range(1,6)),
                                    list(range(6,11)), 30, 25, 12)
            self.assertAlmostEqual(result["expected_home_minus_away_points_next_five_minutes"], expected)
            self.assertAlmostEqual(result["expected_home_minus_away_points_per_minute"], expected / 5.)
            self.assertEqual(result["end_minutes"], 17.)
            self.assertNotIn("home_win_probability", result)
            self.assertNotIn("home_coplay", inputs)

    def test_missing_entire_prior_season_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, prepared, _ = fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "No Regular Season profiles.*2024-25"):
                build_inputs(prepared, raw, "2025-26", list(range(1,6)), list(range(6,11)), 0, 0, 0)

    def test_invalid_states_and_mismatched_feature_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, prepared, _ = fixture(Path(temporary))
            good = dict(prepared_data_dir=prepared, raw_dir=raw, season="2026-27",
                        home_players=list(range(1,6)), away_players=list(range(6,11)),
                        home_score=0, away_score=0, elapsed_minutes=0.)
            for change in [dict(home_players=[1,2,3,4]), dict(away_players=[1,6,7,8,9]),
                           dict(home_players=[True,2,3,4,5]), dict(home_score=-1),
                           dict(away_score=1.5), dict(elapsed_minutes=44),
                           dict(elapsed_minutes=float("nan")), dict(season="2026-28")]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    build_inputs(**(good | change))
            manifest_path = prepared / "feature_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["feature_names"] = list(reversed(manifest["feature_names"]))
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "same exact column order"):
                build_inputs(**good)


if __name__ == "__main__":
    unittest.main()
