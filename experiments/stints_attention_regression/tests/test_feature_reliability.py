"""Reliability screening uses observed values and matched source exposure."""
import copy
import unittest

import numpy as np
import pandas as pd

from experiments.stints_attention_regression.audit_feature_reliability import (
    attempt_denominator, paired_stability, total_attempts,
)


class FeatureReliabilityTests(unittest.TestCase):
    def test_denominators_match_actual_attempt_fields_without_guessing_baseline_n(self):
        columns = {"base_pg_FGA", "base_pg_FG3A", "base_pg_FTA",
                   "ptdef_overall_D_FGA", "ptdef_less_than_6ft_FGA_LT_06",
                   "ptdef_less_than_6ft_NS_FGA_LT_06", "advanced_AST"}
        examples = (
            ("base_pg_FG_PCT", "base_pg", "FG_PCT", "base_pg_FGA"),
            ("base_pg_FG3_PCT", "base_pg", "FG3_PCT", "base_pg_FG3A"),
            ("base_pg_FT_PCT", "base_pg", "FT_PCT", "base_pg_FTA"),
            ("ptdef_overall_D_FG_PCT", "ptdef_overall", "D_FG_PCT", "ptdef_overall_D_FGA"),
            ("ptdef_less_than_6ft_LT_06_PCT", "ptdef_less_than_6ft", "LT_06_PCT", "ptdef_less_than_6ft_FGA_LT_06"),
        )
        for name, family, metric, expected in examples:
            with self.subTest(feature=name):
                self.assertEqual(attempt_denominator(name, dict(family=family, metric=metric), columns), expected)
        self.assertIsNone(attempt_denominator("base_pg_FG_PCT", dict(family="base_pg", metric="FG_PCT"), set()))
        for name, family, metric in (
            ("ptdef_less_than_6ft_NS_LT_06_PCT", "ptdef_less_than_6ft", "NS_LT_06_PCT"),
            ("ptdef_overall_NORMAL_FG_PCT", "ptdef_overall", "NORMAL_FG_PCT"),
            ("advanced_AST_PCT", "advanced", "AST_PCT"),
        ):
            with self.subTest(feature=name):
                self.assertIsNone(attempt_denominator(name, dict(family=family, metric=metric), columns))

    def test_rounded_per_game_counts_use_endpoint_gp_and_preserve_source(self):
        frame = pd.DataFrame({"bucket_FGA": [1.2, 0.0, np.nan, -1.0],
                              "bucket_GP": [10.0, 80.0, 5.0, 3.0],
                              "bucket_G": [1.0, 2.0, 1.0, 1.0],
                              "base_pg_GP": [100.0] * 4})
        metadata = {"bucket_FGA": dict(unit="per_game", per_mode="PerGame",
                                       exposure_games_column="bucket_GP")}
        original, original_metadata = frame.copy(deep=True), copy.deepcopy(metadata)
        estimate, upper, method = total_attempts(frame, "bucket_FGA", metadata)
        np.testing.assert_allclose(estimate, [12.0, 0.0, np.nan, np.nan], equal_nan=True)
        np.testing.assert_allclose(upper, [12.5, 4.0, np.nan, np.nan], equal_nan=True)
        self.assertEqual(method, "rounded_per_game_times_endpoint_GP")
        self.assertGreater(upper[1], 0.0)  # Rounded zero does not establish zero attempts.
        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(metadata, original_metadata)

    def test_source_totals_take_precedence_and_unknown_units_remain_unknown(self):
        frame = pd.DataFrame({"advanced_FGA": [12.0, 0.0, np.nan, -1.0],
                              "advanced_GP": [50.0] * 4})
        original = frame.copy(deep=True)
        metadata = {"advanced_FGA": dict(unit="count", per_mode="PerGame",
                                         exposure_games_column="advanced_GP")}
        estimate, upper, method = total_attempts(frame, "advanced_FGA", metadata)
        np.testing.assert_allclose(estimate, [12.0, 0.0, np.nan, np.nan], equal_nan=True)
        np.testing.assert_allclose(upper, estimate, equal_nan=True)
        self.assertEqual(method, "source_total")
        estimate[0] = -999.0
        self.assertEqual(upper[0], 12.0)
        metadata["advanced_FGA"].update(unit="per_100_possessions", per_mode="Per100Possessions")
        estimate, upper, method = total_attempts(frame, "advanced_FGA", metadata)
        self.assertTrue(np.isnan(estimate).all())
        self.assertTrue(np.isnan(upper).all())
        self.assertEqual(method, "unsupported_denominator_units")
        pd.testing.assert_frame_equal(frame, original)

    def test_annual_stability_pairs_only_observed_consecutive_regular_seasons(self):
        rows = []
        for player in range(32):
            for season, value in (("2020-21", float(player)), ("2021-22", float(2 * player + 1))):
                rows.append(dict(season=season, season_type="Regular Season", player_id=player,
                                 base_pg_GP=1.0 if (player == 2 and season == "2021-22") else 40.0,
                                 base_pg_MIN=10.0 if (player == 2 and season == "2021-22") else 20.0,
                                 feature=np.nan if (player == 1 and season == "2020-21") else value))
                rows.append(dict(season=season, season_type="Playoffs", player_id=player,
                                 base_pg_GP=20.0, base_pg_MIN=40.0,
                                 feature=float(-player if season == "2021-22" else player)))
        # Gaps must not be treated as consecutive annual observations.
        for season in ("2018-19", "2020-21"):
            rows.append(dict(season=season, season_type="Regular Season", player_id=999,
                             base_pg_GP=40.0, base_pg_MIN=20.0, feature=999.0))
        frame = pd.DataFrame(rows).sample(frac=1.0, random_state=3)
        values = frame.pop("feature")
        original, original_values = frame.copy(deep=True), values.copy(deep=True)
        result = paired_stability(frame, values, min_minutes=500)
        self.assertEqual(result["year_pairs"], 31)  # Missing pair excluded; true zero retained.
        self.assertEqual(result["high_exposure_pairs"], 30)  # Both years must meet the threshold.
        self.assertAlmostEqual(result["spearman"], 1.0)
        self.assertAlmostEqual(result["high_exposure_spearman"], 1.0)
        self.assertEqual(len(result["high_exposure_by_transition"]), 1)
        transition = result["high_exposure_by_transition"][0]
        self.assertEqual({key: transition[key] for key in ("from_season_start", "to_season_start", "pairs")},
                         dict(from_season_start=2020, to_season_start=2021, pairs=30))
        self.assertAlmostEqual(transition["spearman"], 1.0)
        pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_series_equal(values, original_values)

    def test_missing_or_constant_values_do_not_produce_a_spurious_stability_score(self):
        frame = pd.DataFrame([
            dict(season=season, season_type="Regular Season", player_id=player,
                 base_pg_GP=40.0, base_pg_MIN=20.0)
            for player in range(4) for season in ("2020-21", "2021-22")
        ])
        missing = paired_stability(frame, pd.Series(np.nan, index=frame.index))
        self.assertEqual(missing["year_pairs"], 0)
        self.assertIsNone(missing["spearman"])
        constant = paired_stability(frame, pd.Series(0.0, index=frame.index))
        self.assertEqual(constant["year_pairs"], 4)
        self.assertIsNone(constant["spearman"])
        self.assertIsNone(constant["high_exposure_spearman"])


if __name__ == "__main__":
    unittest.main()
