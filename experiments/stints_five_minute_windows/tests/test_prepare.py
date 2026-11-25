"""Window labels, boundary states, and whole-game split isolation."""
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_five_minute_windows import prepare
from experiments.stints_regular_season_features.feature_set import feature_set_id


def source_stints():
    rows = []
    # Include a 60-second and a 0.1-second stint; both must remain eligible.
    for number, (start, end, first_player) in enumerate(((0, 600, 1), (600, 601, 11),
                                                        (601, 3000, 12), (3000, 28800, 1))):
        rows.append(dict(stint_id=number, start_tenths=start, end_tenths=end,
                         duration_seconds=(end-start)/10.,
                         home_player_1_id=first_player,
                         **{f"home_player_{i}_id": i for i in range(2, 6)},
                         **{f"away_player_{i}_id": i+5 for i in range(1, 6)}))
    return pd.DataFrame(rows)


def scoring_events():
    return pd.DataFrame(dict(
        elapsed_tenths=[0, 599, 600, 601, 2999, 3000, 3600, 28800],
        home_delta=[1, 2, 0, 3, 0, 2, 0, 3],
        away_delta=[0, 0, 3, 0, 2, 0, 2, 0],
    ))


class WindowPreparationTests(unittest.TestCase):
    def test_short_source_intervals_and_tied_windows_are_not_filtered(self):
        stints = source_stints()
        checked = prepare.validate_stints(stints)
        self.assertEqual(len(checked), 4)
        self.assertEqual(checked.duration_seconds.min(), .1)
        windows = prepare.make_game_windows(stints, scoring_events())
        self.assertEqual(len(windows), 44)
        np.testing.assert_array_equal(windows.start_tenths, np.arange(44)*600)
        self.assertTrue(windows.margin.eq(0).any())
        self.assertTrue(windows.duration_seconds.eq(300).all())

    def test_post_boundary_lineup_and_exact_scoring_events(self):
        windows = prepare.make_game_windows(source_stints(), scoring_events())
        first, second, sixth = windows.iloc[0], windows.iloc[1], windows.iloc[5]
        self.assertEqual(first.home_player_1_id, 1)
        self.assertEqual(second.home_player_1_id, 11)
        self.assertEqual(sixth.home_player_1_id, 1)
        # Events at start are in context; events at end are in the label.
        self.assertEqual(first.start_home_points, 1)
        self.assertEqual(first.start_away_points, 0)
        self.assertEqual(first.home_points, 7)
        self.assertEqual(first.away_points, 5)
        self.assertEqual(first.margin, 2)
        self.assertEqual(second.start_home_points, 3)
        self.assertEqual(second.start_away_points, 3)
        self.assertEqual(second.home_points, 5)
        self.assertEqual(second.away_points, 4)
        self.assertEqual(windows.iloc[-1].home_points, 3)

    def test_future_rotations_do_not_change_an_earlier_starting_lineup(self):
        stints = source_stints()
        before = prepare.make_game_windows(stints, scoring_events())
        stints.loc[stints.start_tenths.eq(601), "home_player_1_id"] = 99
        after = prepare.make_game_windows(stints, scoring_events())
        columns = [*sum(prepare.PLAYER_COLUMNS.values(), []), "score_margin_at_start", "margin"]
        pd.testing.assert_series_equal(before.iloc[0][columns], after.iloc[0][columns])

    def test_missing_clock_is_rejected_instead_of_silently_filled(self):
        stints = source_stints().drop(index=1)
        with self.assertRaisesRegex(ValueError, "incomplete_or_overlapping"):
            prepare.make_game_windows(stints, scoring_events())

    def test_duplicate_players_and_overlapping_intervals_are_rejected(self):
        stints = source_stints()
        stints.loc[0, "away_player_1_id"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate_source_players"):
            prepare.validate_stints(stints)
        stints = source_stints()
        stints.loc[1, "start_tenths"] = 599
        stints.loc[1, "duration_seconds"] = .2
        with self.assertRaisesRegex(ValueError, "incomplete_or_overlapping"):
            prepare.validate_stints(stints)

    def test_source_and_event_order_do_not_affect_windows(self):
        expected = prepare.make_game_windows(source_stints(), scoring_events())
        actual = prepare.make_game_windows(source_stints().iloc[::-1], scoring_events().iloc[::-1])
        pd.testing.assert_frame_equal(expected, actual)

    def test_all_windows_inherit_one_randomized_game_partition(self):
        games = pd.DataFrame(dict(game_id=[f"g{i}" for i in range(20)]))
        first = prepare.shuffled_game_split(games, 42)
        second = prepare.shuffled_game_split(games, 42)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first.split.value_counts().to_dict(), dict(train=14, dev=3, test=3))
        self.assertNotEqual(first.game_id.tolist(), games.game_id.tolist())
        windows = pd.DataFrame(dict(game_id=np.repeat(games.game_id, 44), start=np.tile(np.arange(44), len(games))))
        assigned = windows.merge(first[["game_id", "split"]], on="game_id", validate="many_to_one")
        self.assertTrue(assigned.groupby("game_id").split.nunique().eq(1).all())
        self.assertEqual(len(assigned), 20*44)

    def test_requested_profiles_are_lagged_regular_season_only(self):
        rows = prepare.make_game_windows(source_stints(), scoring_events())
        rows["season"] = "2022-23"
        rows["season_type"] = "Playoffs"
        rows["profile_season"] = prepare.previous_season("2022-23")
        requests = prepare.profile_key_sets(rows)
        self.assertEqual({key[:2] for key in requests}, {("2021-22", "Regular Season")})
        self.assertIn(("2021-22", "Regular Season", 11), requests)
        self.assertIn(("2021-22", "Regular Season", 12), requests)
        self.assertNotIn(("2022-23", "Regular Season", 12), requests)

    def test_end_to_end_uses_prior_profiles_train_only_scaling_and_compact_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, cache, output = root/"raw", root/"cache", root/"prepared"
            for path in (raw/"stints", raw/"profiles", cache/"2021-22"):
                path.mkdir(parents=True)
            games, stints, profiles = [], [], []
            for number in range(12):
                game_id = f"g{number:02d}"
                game = dict(game_id=game_id, season="2021-22", season_type="Regular Season",
                            game_date=f"2021-12-{number+1:02d}",
                            home_team_id=100, away_team_id=200, pbp_final_home=2, pbp_final_away=3)
                games.append(game)
                source = source_stints()
                for column in sum(prepare.PLAYER_COLUMNS.values(), []):
                    source[column] += number*100
                source["home_points"] = [2, 0, 0, 0]
                source["away_points"] = [0, 0, 0, 3]
                for key, value in game.items():
                    source[key] = value
                stints.append(source)
                pd.DataFrame(dict(clock=["PT11M0.00S", "PT0M0.00S"], period=[1, 4],
                    actionNumber=[1, 2], actionType=["Made Shot", "Made Shot"],
                    teamId=[100, 200], shotValue=[2, 3])).to_parquet(cache/"2021-22"/f"{game_id}_pbp.parquet", index=False)
                for player in range(1, 13):
                    # Player11 has no previous-season profile. Their current
                    # season profile is forbidden as a fallback.
                    if player != 11:
                        profiles.append(dict(season="2020-21", season_type="Regular Season", player_id=number*100+player,
                                             skill=float(number*100+player), unused=0.))
                    profiles.append(dict(season="2021-22", season_type="Regular Season", player_id=number*100+player,
                                         skill=1e6+number*100+player, unused=0.))
            for name in ("discovered_games", "nba_games"):
                pd.DataFrame(games).to_parquet(raw/"stints"/f"{name}.parquet", index=False)
            pd.concat(stints, ignore_index=True).to_parquet(raw/"stints/nba_5v5_stints.parquet", index=False)
            pd.DataFrame(profiles).to_parquet(raw/"profiles/profiles.parquet", index=False)
            (raw/"profiles/feature_manifest.json").write_text(json.dumps(dict(feature_timing="same_season_final", features={})))
            names = ["skill", "unused", "has_season_profile", "season_stats_missing_fraction"]
            plan = root/"plan.json"
            plan.write_text(json.dumps(dict(feature_names=names, source_feature_names=["skill", "unused"], missing_fraction_denominator=2)))
            selected = [name for name in names if name != "unused"]
            spec = dict(original_feature_names=names, feature_names=selected, excluded_feature_names=["unused"],
                original_feature_count=4, feature_count=3, excluded_feature_count=1,
                profile_source_policy="regular_season_only", missing_profile_policy="training_imputation_with_presence_flag")
            spec["feature_set_id"] = feature_set_id(spec)
            spec_path = root/"selection.json"
            spec_path.write_text(json.dumps(spec))
            with patch.object(prepare, "FEATURE_PLAN", plan):
                report = prepare.prepare(output, raw_dir=raw, cache_roots=[cache], feature_set_path=spec_path)
            self.assertEqual(report["windows"], 12*44)
            self.assertEqual(report["short_stints_used"], 24)
            self.assertEqual(report["subminute_stints_used"], 12)
            self.assertFalse(report["duration_filter_applied"])
            self.assertEqual(report["missing_profile_keys"], 12)
            keys = pd.read_parquet(output/"profile_keys.parquet")
            self.assertEqual(set(keys.season), {"2020-21"})
            state = json.loads((output/"preprocessing.json").read_text())
            training = keys[keys.used_in_training]
            observed = training.loc[training.has_season_profile, "player_id"].to_numpy(float)
            lo, hi = np.percentile(observed, [.5, 99.5])
            self.assertAlmostEqual(state["impute_values"][0], np.clip(observed, lo, hi).mean())
            self.assertEqual(state["training_unique_profiles"], len(training))
            table = np.load(output/"profiles.npy", allow_pickle=False)
            np.testing.assert_array_equal(table[:,1], keys.has_season_profile.to_numpy(np.float32))
            identities = {}
            for split in prepare.SPLITS:
                with np.load(output/f"{split}.npz", allow_pickle=False) as archive:
                    self.assertEqual(archive["home_indices"].shape[1], 5)
                    self.assertEqual(archive["context"].shape[1], 2)
                    self.assertNotIn("home_coplay", archive.files)
                    self.assertTrue(np.any(archive["margin"] == 0))
                    identities[split] = set(archive["game_ids"])
            self.assertFalse(identities["train"] & identities["dev"])
            self.assertFalse(identities["train"] & identities["test"])
            self.assertFalse(identities["dev"] & identities["test"])


if __name__ == "__main__":
    unittest.main()
