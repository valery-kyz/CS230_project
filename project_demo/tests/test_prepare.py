"""Check local coverage, lineup alignment, and frozen training preprocessing."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.prepare import prepare
from nba_lineup_demo.seasons import GAME_SEASONS, PROFILE_SEASON_BY_GAME
from tests.fixtures import GAME_ID, HELD_OUT_PLAYER, STATS_FEATURE, SUBSTITUTE, write_fixture


class PrepareTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.folder = Path(temp)
        self.raw = write_fixture(self.folder)

    def edit_table(self, relative_path, update):
        path = self.raw / relative_path
        update(pd.read_parquet(path)).to_parquet(path, index=False)

    def test_missing_file_and_coverage_stop_before_outputs(self):
        output = self.folder / "missing"
        file = self.raw / "profiles/feature_manifest.json"
        manifest = file.read_text()
        file.unlink()
        with self.assertRaisesRegex(ValueError, "profiles/feature_manifest.json"):
            prepare(self.raw, output)
        self.assertFalse(output.exists())
        file.write_text(manifest)

        self.edit_table("stints/nba_5v5_stints.parquet",
                        lambda rows: rows.loc[~((rows.season == "2017-18") & (rows.season_type == "Playoffs"))])
        with self.assertRaisesRegex(ValueError, "2017-18.*Playoffs"):
            prepare(self.raw, output)
        self.assertFalse(output.exists())

        write_fixture(self.folder)
        self.edit_table("profiles/profiles.parquet", lambda rows: rows.loc[rows.season != "2016-17"])
        with self.assertRaisesRegex(ValueError, "2016-17"):
            prepare(self.raw, output)
        self.assertFalse(output.exists())

    def test_games_with_gaps_and_defects_are_distinguished(self):
        # Extra losses in a populated phase preserve preflight coverage.
        recovered = "0000000017"
        excluded = "0000000018"
        missing = "0000000019"
        invalid = "0000000005"
        self.edit_table("stints/nba_5v5_stints.parquet", lambda rows: rows.loc[rows.game_id != excluded])
        self.edit_table("boxscores/player_game_stats.parquet", lambda rows: rows.loc[rows.game_id != missing])
        self.edit_table("stints/nba_5v5_stints.parquet", lambda rows: rows.assign(
            end_tenths=rows.end_tenths.where(rows.game_id != invalid, 28799),
            duration_seconds=rows.duration_seconds.where(rows.game_id != invalid, 2879.9)))

        discovery = pd.read_parquet(self.raw / "stints/discovered_games.parquet").set_index("game_id")
        evidence = []
        for game_id in (excluded, recovered):
            row = discovery.loc[game_id]
            evidence.append({"game_id": game_id, "season": row.season, "season_type": row.season_type,
                             "game_date": row.game_date, "reason": "no_valid_exact_5v5_intervals_in_cached_rotations"})
        (self.raw / "stints/seed_source_game_exclusions.json").write_text(json.dumps(evidence))
        output = self.folder / "prepared"
        audit = prepare(self.raw, output)
        self.assertEqual({row["game_id"] for row in audit["acquisition_gaps"]}, {missing})
        self.assertEqual({row["game_id"] for row in audit["exclusions"]}, {excluded, invalid})
        games = pd.read_parquet(output / "games.parquet")
        self.assertIn(recovered, set(games.game_id))

    def test_profiles_short_stints_overtime_and_padding_align(self):
        self.edit_table("boxscores/player_game_games.parquet", lambda rows: rows.assign(
            pbp_final_home=rows.pbp_final_home.where(rows.game_id != GAME_ID)))
        output = self.folder / "prepared"
        audit = prepare(self.raw, output)
        games = pd.read_parquet(output / "games.parquet").set_index("game_id")
        roster = pd.read_parquet(output / "rosters.parquet")
        profile = pd.read_parquet(output / "profiles.parquet")
        self.assertEqual(audit["roster_width"], 6)
        player = roster[(roster.player_id == 101) & roster.game_id.isin((GAME_ID, "0000000002"))]
        self.assertEqual(set(player.profile_season), {"2016-17"})
        self.assertEqual(set(player.profile_season_type), {"Regular Season"})
        value = profile.loc[(profile.season == "2016-17") & (profile.player_id == 101), STATS_FEATURE].item()
        self.assertEqual(value, 12.0)

        game = games.loc[GAME_ID]
        self.assertEqual(game.home_points, 102)
        active = roster[(roster.game_id == GAME_ID) & (roster.side == "home")].sort_values("slot")
        self.assertEqual(list(active.player_id), [101, 102, 103, 104, 105, SUBSTITUTE])
        self.assertAlmostEqual(active.iloc[-1].weight, 1 / 14_400)
        with np.load(output / f"{game.partition}.npz", allow_pickle=False) as arrays:
            row = game.row
            names = audit["feature_names"]
            self.assertEqual(arrays["home"][row, 5, names.index("has_season_profile")], 0.0)
            self.assertEqual(arrays["home"][row, 5, names.index("season_stats_missing_fraction")], 1.0)
            self.assertEqual(arrays["home_coplay"][row, 5, 0], 1.0)
            self.assertEqual(arrays["home_coplay"][row, 5, 4], 0.0)
            self.assertEqual(arrays["cross_coplay"][row, 5, 0], 1.0)
            np.testing.assert_array_equal(arrays["away"][row, 5], np.zeros(507))

        overtime = games.loc["0000000002"]
        with np.load(output / f"{overtime.partition}.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["home_coplay"][overtime.row, 0, 0], 53 * 60)

    def test_reference_shuffle_chronology_and_fit_isolation(self):
        first = self.folder / "shuffled"
        prepare(self.raw, first)
        games = pd.read_parquet(first / "games.parquet")
        ordered = games.sort_values(["game_date", "game_id"]).game_id.to_numpy()
        training_count = round(len(ordered) * 2743 / 3914)
        expected = ordered[np.random.default_rng(42).permutation(len(ordered))[:training_count]]
        actual = games.loc[games.partition == "train"].sort_values("row").game_id
        np.testing.assert_array_equal(actual, expected)

        # This profile is used in a held-out game and occurs in no training roster.
        self.assertNotIn("0000000002", set(actual))
        second = self.folder / "repeat"
        self.edit_table("profiles/profiles.parquet", lambda rows: rows.assign(
            **{STATS_FEATURE: rows[STATS_FEATURE].where(rows.player_id != HELD_OUT_PLAYER, 100.0)}))
        prepare(self.raw, second)
        self.assertEqual((first / "preprocessing.json").read_text(), (second / "preprocessing.json").read_text())
        pd.testing.assert_frame_equal(games, pd.read_parquet(second / "games.parquet"))

        chronological = self.folder / "chronological"
        prepare(self.raw, chronological, split_strategy="chronological")
        dates = pd.read_parquet(chronological / "games.parquet").set_index("game_date").partition
        self.assertEqual(dates.loc["2025-11-07"], "train")
        self.assertEqual(dates.loc["2025-11-08"], "validation")
        self.assertEqual(dates.loc["2026-01-30"], "validation")
        self.assertEqual(dates.loc["2026-01-31"], "test")

    def test_preparation_cannot_replace_an_existing_split(self):
        output = self.folder / "prepared"
        output.mkdir()
        prepare(self.raw, output)
        manifest = (output / "manifest.json").read_bytes()
        test_games = (output / "test.npz").read_bytes()

        with self.assertRaisesRegex(ValueError, "new or empty prepared output directory"):
            prepare(self.raw, output, split_strategy="chronological")

        self.assertEqual((output / "manifest.json").read_bytes(), manifest)
        self.assertEqual((output / "test.npz").read_bytes(), test_games)

    def test_matched_windows_and_phase_specific_profiles(self):
        supplement = self.folder / "final_profiles"
        supplement.mkdir()
        manifest_path = self.raw / "profiles/feature_manifest.json"
        (supplement / manifest_path.name).write_text(manifest_path.read_text())
        profiles = pd.read_parquet(self.raw / "profiles/profiles.parquet")
        current_seasons = {prior: current for current, prior in PROFILE_SEASON_BY_GAME.items()}
        playoffs = profiles.assign(season=profiles.season.map(current_seasons), season_type="Playoffs")
        latest = profiles.loc[profiles.season == "2024-25"].assign(season="2025-26")
        substitute = profiles.loc[(profiles.player_id == 101) & (profiles.season == "2017-18")]
        pd.concat([playoffs, latest, substitute.assign(player_id=SUBSTITUTE)]).to_parquet(
            supplement / "profiles.parquet", index=False)

        recent, all_years, final = (self.folder / label for label in ("recent", "all_years", "final"))
        for output, window, timing in ((recent, 3, "opening-fill"), (all_years, 9, "opening-fill"),
                                       (final, 9, "season-end")):
            prepare(self.raw, output, training_seasons=window, profile_timing=timing,
                    profile_dirs=[supplement], seed=43)
        games = pd.read_parquet(all_years / "games.parquet")
        older = games.loc[~games.season.isin(GAME_SEASONS[-3:])]
        self.assertEqual(set(older.partition), {"train"})
        self.assertEqual(list(older.season.unique()), list(GAME_SEASONS[-6:-3] + GAME_SEASONS[:3]))
        for partition in ("validation", "test"):
            recent_games = pd.read_parquet(recent / "games.parquet", filters=[("partition", "=", partition)])
            for path in (all_years, final):
                other = pd.read_parquet(path / "games.parquet", filters=[("partition", "=", partition)])
                pd.testing.assert_frame_equal(recent_games, other)
        self.assertEqual((recent / "preprocessing.json").read_text(),
                         (all_years / "preprocessing.json").read_text())

        roster = pd.read_parquet(all_years / "rosters.parquet")
        regular = roster.loc[roster.game_id == GAME_ID].set_index("player_id")
        self.assertEqual(regular.loc[101, "profile_season"], "2016-17")
        self.assertEqual(regular.loc[SUBSTITUTE, "profile_season"], "2017-18")
        playoff_id = games.loc[(games.season == "2017-18") & (games.season_type == "Playoffs"), "game_id"].item()
        roster = pd.read_parquet(final / "rosters.parquet", filters=[("game_id", "=", playoff_id)])
        self.assertEqual(set(roster.profile_season), {"2017-18"})
        self.assertEqual(set(roster.profile_season_type), {"Playoffs"})


if __name__ == "__main__":
    unittest.main()
