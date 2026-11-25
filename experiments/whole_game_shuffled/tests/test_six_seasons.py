"""Six-season roster/PBP adaptation and dynamic split coverage checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled import prepare_six_seasons as prepare
from experiments.whole_game_shuffled.run import summarize


class SixSeasonTests(unittest.TestCase):
    def test_scaled_split_counts_preserve_original_proportions_and_exact_coverage(self):
        self.assertEqual(prepare.split_counts(3914), prepare.ORIGINAL_COUNTS)
        for size in (12, 7700, 7718):
            counts = prepare.split_counts(size)
            self.assertEqual(sum(counts.values()), size)
            self.assertTrue(all(value > 0 for value in counts.values()))
            self.assertLess(abs(counts["train"]/size - 2743/3914), 1/size)

    def test_summary_uses_measured_counts_instead_of_three_season_constants(self):
        rows = [dict(variant=variant, seed=seed, parameters=508, splits={})
                for variant in ("ridge", "logistic", "mean_pool", "cross_minutes", "set_fixed_minutes", "cross_coplay")
                for seed in (42, 43, 44)]
        counts = dict(train=5400, dev=1145, test=1160)
        self.assertEqual(summarize(rows, (42, 43, 44), split_counts=counts)["split_counts"], counts)

    def test_zero_minute_roster_rows_and_missing_box_pbp_scores_are_adapted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("stints", "boxscores", "profiles"):
                (root / name).mkdir()
            games, boxes, players, stints, profiles = [], [], [], [], []
            for year, season in enumerate(prepare.EXPECTED_SEASONS):
                for number in range(2):
                    game_id = f"g{year}_{number}"
                    game = dict(game_id=game_id, season=season, season_type="Regular Season",
                                game_date=pd.Timestamp(f"{2020+year}-12-{number+1:02d}"),
                                home_team_id=1001, away_team_id=1002, pbp_final_home=100, pbp_final_away=90)
                    games.append(game)
                    boxes.append(game | dict(pbp_final_home=np.nan, pbp_final_away=np.nan))
                    for home in (True, False):
                        for slot in range(5):
                            players.append(game | dict(team_id=1001 if home else 1002,
                                opponent_team_id=1002 if home else 1001, is_home=home,
                                player_id=slot+1 if home else slot+6, minutes=48., minutes_seconds=2880.,
                                pts=20 if home else 18))
                    players.append(game | dict(team_id=1001, opponent_team_id=1002, is_home=True,
                                               player_id=11, minutes=0., minutes_seconds=0., pts=0))
                    stints.append(game | dict(start_tenths=0, end_tenths=28800, duration_seconds=2880.,
                        **{f"home_player_{i}_id": i for i in range(1, 6)},
                        **{f"away_player_{i}_id": i+5 for i in range(1, 6)}))
                for player in range(1, 11):
                    profiles.append(dict(season=season, season_type="Regular Season", player_id=player, skill=float(player)))
            pd.DataFrame(games).to_parquet(root / "stints/discovered_games.parquet", index=False)
            pd.DataFrame(games).to_parquet(root / "stints/nba_games.parquet", index=False)
            pd.DataFrame(boxes).to_parquet(root / "boxscores/player_game_games.parquet", index=False)
            pd.DataFrame(players).to_parquet(root / "boxscores/player_game_stats.parquet", index=False)
            pd.DataFrame(stints).to_parquet(root / "stints/nba_5v5_stints.parquet", index=False)
            pd.DataFrame(profiles).to_parquet(root / "profiles/profiles.parquet", index=False)
            (root / "profiles/feature_manifest.json").write_text(json.dumps({"features": {"skill": {"kind": "statistic"}}}))
            plan = root / "feature_plan.json"
            plan.write_text(json.dumps(dict(feature_names=["skill", "has_season_profile", "season_stats_missing_fraction"],
                                            source_feature_names=["skill"], missing_fraction_denominator=1)))
            with patch.object(prepare, "FEATURE_PLAN", plan):
                bundle = prepare.load_six_seasons(root)
            self.assertEqual(len(bundle["games"]), 12)
            self.assertEqual(bundle["coverage"]["zero_minute_dnp_rows_ignored"], 12)
            self.assertEqual(bundle["coverage"]["quarantined_games"], 0)
            np.testing.assert_array_equal(bundle["unchanged"]["score"], np.full(12, 10, np.float32))
            np.testing.assert_allclose(bundle["unchanged"]["home_weights"], .2)
            np.testing.assert_array_equal(bundle["unchanged"]["cross_coplay"], np.full((12, 5, 5), 2880, np.float32))
            self.assertTrue(bundle["slots"].player_id.le(10).all())
            # A conflicting finite box-score final is quarantined, never silently replaced.
            boxes[-1]["pbp_final_home"] = 101
            pd.DataFrame(boxes).to_parquet(root / "boxscores/player_game_games.parquet", index=False)
            with patch.object(prepare, "FEATURE_PLAN", plan):
                changed = prepare.load_six_seasons(root)
            self.assertEqual(len(changed["games"]), 11)
            self.assertIn("boxscore_pbp_score_metadata_mismatch", changed["coverage"]["exclusions"][0]["reasons"])


if __name__ == "__main__":
    unittest.main()
