"""Actual matchups, clipped exposures, and unchanged parent window labels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_five_minute_windows.prepare import make_game_windows, shuffled_game_split, digest
from experiments.stints_five_minute_lineups import prepare


def source_stints(offset=0):
    rows = []
    # Player11 appears for 0.1 second strictly between minute anchors. They
    # are absent from all starting-only window inputs but must be included now.
    for number, (start, end, player) in enumerate(((0, 601, 1), (601, 602, 11),
                                                  (602, 3000, 12), (3000, 28800, 1))):
        rows.append(dict(stint_id=number, start_tenths=start, end_tenths=end,
            duration_seconds=(end-start)/10., home_points=0, away_points=0,
            garbage_time=number == 1,
            home_player_1_id=offset+player,
            **{f"home_player_{i}_id": offset+i for i in range(2, 6)},
            **{f"away_player_{i}_id": offset+i+5 for i in range(1, 6)}))
    return pd.DataFrame(rows)


class OverlapTests(unittest.TestCase):
    def test_all_matchups_include_a_subsecond_player_missing_from_minute_anchors(self):
        stints = source_stints()
        positions, ticks = prepare.window_overlaps(stints, np.array([0]), np.array([3000]))
        np.testing.assert_array_equal(positions[0], [0, 1, 2])
        np.testing.assert_array_equal(ticks[0], [601, 1, 2398])
        self.assertEqual(ticks[0].sum(), 3000)
        self.assertEqual(stints.iloc[positions[0][1]].home_player_1_id, 11)
        self.assertGreater(np.float32(ticks[0][1]/3000), 0)

    def test_boundary_touching_stints_get_zero_exposure(self):
        positions, ticks = prepare.window_overlaps(source_stints(), np.array([3000]), np.array([6000]))
        np.testing.assert_array_equal(positions[0], [3])
        np.testing.assert_array_equal(ticks[0], [3000])

    def test_overlap_clips_partial_first_and_last_stints(self):
        positions, ticks = prepare.window_overlaps(source_stints(), np.array([600]), np.array([3600]))
        np.testing.assert_array_equal(positions[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(ticks[0], [1, 1, 2398, 600])

    def test_source_time_gaps_and_bad_windows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            prepare.window_overlaps(source_stints().drop(index=1), [0], [3000])
        with self.assertRaisesRegex(ValueError, "five-minute"):
            prepare.window_overlaps(source_stints(), [0], [2999])


class EndToEndTests(unittest.TestCase):
    def test_parent_labels_splits_order_and_all_actual_training_players(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, parent, output = root/"raw", root/"parent", root/"output"
            (raw/"stints").mkdir(parents=True)
            (raw/"profiles").mkdir()
            parent.mkdir()
            games = pd.DataFrame([dict(game_id=f"g{i:02d}", season="2021-22", season_type="Regular Season",
                                      game_date=f"2021-12-{i+1:02d}") for i in range(12)])
            games = shuffled_game_split(games)
            games.to_parquet(parent/"games_audit.parquet", index=False)
            sources, windows, profiles = [], [], []
            events = pd.DataFrame(dict(elapsed_tenths=[500, 1500, 28000], home_delta=[2, 0, 3], away_delta=[0, 3, 0]))
            for game in games.itertuples(index=False):
                number = int(game.game_id[1:])
                frame = source_stints(number*100)
                frame["game_id"] = game.game_id
                frame["home_points"] = [2, 0, 0, 3]
                frame["away_points"] = [0, 0, 3, 0]
                sources.append(frame)
                w = make_game_windows(frame, events)
                for name in ("game_id", "season", "season_type", "game_date", "split", "shuffled_game_index"):
                    w[name] = getattr(game, name)
                w["profile_season"] = "2020-21"
                windows.append(w)
                for player in range(1, 13):
                    if player != 11:
                        profiles.append(dict(season="2020-21", season_type="Regular Season", player_id=number*100+player,
                                             skill=float(number*100+player), unused=0.))
                    profiles.append(dict(season="2021-22", season_type="Regular Season", player_id=number*100+player,
                                         skill=1e6+number*100+player, unused=0.))
            pd.concat(sources, ignore_index=True).to_parquet(raw/"stints/nba_5v5_stints.parquet", index=False)
            pd.DataFrame(profiles).to_parquet(raw/"profiles/profiles.parquet", index=False)
            (raw/"profiles/feature_manifest.json").write_text(json.dumps(dict(feature_timing="same_season_final", features={})))
            names = ["skill", "has_season_profile", "season_stats_missing_fraction"]
            manifest = dict(feature_names=names, feature_count=3, source_feature_names=["skill", "unused"],
                            missing_fraction_denominator=2, feature_timing="previous_season_regular_season_final")
            (parent/"feature_manifest.json").write_text(json.dumps(manifest))
            (parent/"feature_set.json").write_text(json.dumps({"feature_names": names}))
            (parent/"split_manifest.json").write_text(json.dumps(dict(seed=42, protocol="uniform_game_permutation_once")))
            all_windows = pd.concat(windows, ignore_index=True)
            for split in prepare.SPLITS:
                audit = all_windows.loc[all_windows.split.eq(split)].copy().reset_index(drop=True)
                audit["array_index"] = np.arange(len(audit))
                audit.to_parquet(parent/f"{split}_audit.parquet", index=False)
                np.savez_compressed(parent/f"{split}.npz",
                    context=np.column_stack([audit.score_margin_at_start/20, audit.elapsed_game_minutes/48]).astype(np.float32),
                    margin=audit.margin.to_numpy(np.float32), game_ids=audit.game_id.to_numpy(dtype=str),
                    start_tenths=audit.start_tenths.to_numpy(np.int32), end_tenths=audit.end_tenths.to_numpy(np.int32))
            parent_hashes = {p.name: digest(p) for p in parent.iterdir()}
            source = raw/"stints/nba_5v5_stints.parquet"
            report = dict(status="complete", raw_dir=str(raw), seed=42,
                          requested_profiles=12*11,
                          source_sha256={str(source.resolve()): digest(source)}, output_sha256=parent_hashes)
            (parent/"build_report.json").write_text(json.dumps(report))
            plan = root/"plan.json"
            plan.write_text(json.dumps(dict(feature_names=names, source_feature_names=["skill", "unused"], missing_fraction_denominator=2)))
            with patch.object(prepare, "FEATURE_PLAN", plan):
                result = prepare.prepare(output, parent_dir=parent, raw_dir=raw)
            self.assertEqual(result["windows"], 12*44)
            self.assertEqual(result["source_segments"], 12*4)
            self.assertEqual(result["additional_profile_keys"], 12)
            self.assertFalse(result["duration_filter_applied"])
            self.assertFalse(result["forecasting_appropriate"])
            self.assertEqual(result["subminute_stints_used"], 12)
            keys = pd.read_parquet(output/"profile_keys.parquet")
            self.assertEqual(set(keys.season), {"2020-21"})
            self.assertEqual(int((~keys.has_season_profile).sum()), 12)
            table = np.load(output/"profiles.npy", allow_pickle=False)
            np.testing.assert_array_equal(table[:, 1], keys.has_season_profile.to_numpy(np.float32))
            state = json.loads((output/"preprocessing.json").read_text())
            self.assertEqual(state["training_unique_profiles"], int(keys.used_in_training.sum()))
            observed = keys.loc[keys.used_in_training & keys.has_season_profile, "player_id"].to_numpy(float)
            lower, upper = np.percentile(observed, [.5, 99.5])
            self.assertAlmostEqual(state["impute_values"][0], np.clip(observed, lower, upper).mean())
            for split in prepare.SPLITS:
                with np.load(output/f"{split}.npz", allow_pickle=False) as archive, np.load(parent/f"{split}.npz", allow_pickle=False) as original:
                    for key in original.files:
                        np.testing.assert_array_equal(archive[key], original[key])
                    self.assertTrue(np.all(archive["overlap_tenths"].sum(1) == 3000))
                    np.testing.assert_array_equal(archive["duration_weights"], (archive["overlap_tenths"]/3000).astype(np.float32))
                    self.assertNotIn("segment_scores", archive.files)
                    self.assertNotIn("segment_context", archive.files)
                    self.assertTrue(np.all(archive["segment_indices"][archive["duration_weights"] == 0] == 0))


if __name__ == "__main__":
    unittest.main()
