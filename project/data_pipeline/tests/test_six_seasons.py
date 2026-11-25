"""Offline checks for stop-on-failure, copy integrity, and discovery auditing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from project.data_pipeline import six_seasons as workflow
from project.data_pipeline.prepare import select_stints
from project.download import stints


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "raw"
        self.source.mkdir()
        (self.source / "sample.json").write_text('{"original": true}')
        self.raw = self.root / "raw_6seasons"
        self.audit = self.root / "audit"
        self.config = self.root / "splits.json"
        self.config.write_text('{}')
        for name, value in (("ROOT", self.root), ("SOURCE", self.source), ("RAW", self.raw),
                            ("AUDIT", self.audit), ("CONFIGS", [self.config])):
            patched = patch.object(workflow, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def test_init_preserves_original_and_rerun_does_not_recursively_copy(self):
        expected = workflow.snapshot(self.source)
        workflow.initialize()
        (self.raw / "downloaded.json").write_text('{}')
        workflow.initialize()
        self.assertEqual(workflow.snapshot(self.source), expected)
        self.assertTrue((self.raw / "downloaded.json").exists())
        self.assertFalse((self.raw / "raw").exists())

    def test_init_rejects_existing_unmanaged_folder(self):
        self.raw.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            workflow.initialize()

    def test_original_mutation_blocks_next_stage(self):
        workflow.initialize()
        (self.source / "sample.json").write_text('{"original": false}')
        with patch.object(workflow, "run_module") as run:
            with self.assertRaisesRegex(ValueError, "Original"):
                workflow.download("stints")
            run.assert_not_called()

    def test_partial_profiles_never_receive_success_marker(self):
        workflow.initialize()
        output = self.raw / "profiles"
        output.mkdir()
        (output / "collection_report.json").write_text(json.dumps({"status": "partial_optional"}))
        with patch.object(workflow, "run_module"):
            with self.assertRaisesRegex(ValueError, "not complete"):
                workflow.download("profiles")
        self.assertFalse((self.audit / "profiles.json").exists())

    def test_failed_finalization_does_not_certify_downloads(self):
        workflow.initialize()
        with patch.object(workflow, "check_download"), \
                patch.object(workflow, "verify_raw", side_effect=ValueError("invalid boxscore totals")):
            with self.assertRaisesRegex(ValueError, "invalid boxscore"):
                workflow.finalize_downloads()
        self.assertFalse((self.audit / "raw_verified.json").exists())
        self.assertFalse((self.audit / "stints.json").exists())
        self.assertFalse((self.audit / "boxscores.json").exists())

    def test_changed_config_blocks_preparation(self):
        workflow.initialize()
        workflow.write(self.audit / "raw_verified.json", dict(
            files=workflow.snapshot(self.raw), configs=workflow.config_snapshot()))
        self.config.write_text('{"changed": true}')
        with patch.object(workflow, "run_module") as run:
            with self.assertRaisesRegex(ValueError, "settings changed"):
                workflow.prepare("stints")
            run.assert_not_called()

    def test_all_stops_before_preparation_after_download_error(self):
        with patch.object(workflow, "initialize"), patch.object(workflow, "download", side_effect=ValueError("download failed")), \
                patch.object(workflow, "prepare") as prepare, patch("sys.argv", ["six_seasons", "all"]):
            with self.assertRaises(SystemExit) as stopped:
                workflow.main()
            self.assertEqual(stopped.exception.code, 1)
            prepare.assert_not_called()

    def test_incomplete_existing_preparation_is_preserved(self):
        workflow.initialize()
        workflow.write(self.audit / "raw_verified.json", dict(
            files=workflow.snapshot(self.raw), configs=workflow.config_snapshot()))
        output = self.root / "incomplete"
        output.mkdir()
        sentinel = output / "partial.npz"
        sentinel.write_bytes(b"partial")
        with patch.object(workflow, "verify_prepared", side_effect=ValueError("incomplete")), \
                patch.object(workflow, "run_module") as run:
            with self.assertRaisesRegex(ValueError, "fresh --output-dir"):
                workflow.prepare("stints", output)
            run.assert_not_called()
        self.assertEqual(sentinel.read_bytes(), b"partial")

    def test_default_stint_preparation_requests_all_source_rows(self):
        workflow.initialize()
        workflow.write(self.audit / "raw_verified.json", dict(
            files=workflow.snapshot(self.raw), configs=workflow.config_snapshot()))
        with patch.object(workflow, "run_module") as run, \
                patch.object(workflow, "verify_prepared", return_value={"status": "passed"}):
            workflow.prepare("stints")
        stage, module, arguments = run.call_args.args
        self.assertEqual(stage, "prepare-stints")
        self.assertEqual(module, "project.data_pipeline.prepare")
        self.assertEqual(arguments[arguments.index("--stint-policy") + 1], "all")
        self.assertEqual(arguments[arguments.index("--output-dir") + 1],
                         self.root / "data/processed/stints_6seasons_unfiltered")

    def test_default_stint_preparation_rejects_existing_filtered_output(self):
        workflow.initialize()
        workflow.write(self.audit / "raw_verified.json", dict(
            files=workflow.snapshot(self.raw), configs=workflow.config_snapshot()))
        output = self.root / "previously_filtered"
        output.mkdir()
        workflow.write(output / "summary.json", {"stint_policy": "filtered"})
        with patch.object(workflow, "verify_prepared") as verify, \
                patch.object(workflow, "run_module") as run:
            with self.assertRaisesRegex(ValueError, "different stint policy"):
                workflow.prepare("stints", output)
            verify.assert_not_called()
            run.assert_not_called()
        self.assertEqual(workflow.read(output / "summary.json"), {"stint_policy": "filtered"})

    def test_preparation_rejects_previous_feature_cleaning_without_overwriting(self):
        workflow.initialize()
        workflow.write(self.audit / "raw_verified.json", dict(
            files=workflow.snapshot(self.raw), configs=workflow.config_snapshot()))
        output = self.root / "old_features"
        original = {"stint_policy": "all"}
        workflow.write(output / "summary.json", original)
        with patch.object(workflow, "verify_prepared") as verify, patch.object(workflow, "run_module") as run:
            with self.assertRaisesRegex(ValueError, "different feature cleaning policy"):
                workflow.prepare("stints", output)
            verify.assert_not_called()
            run.assert_not_called()
        self.assertEqual(workflow.read(output / "summary.json"), original)

    def test_discovery_inventory_survives_failed_game_downloads(self):
        output = self.root / "stints"

        def discover(season, phase, *args):
            return [stints.GameMeta("0022000001" if phase == "Regular Season" else "0042000001",
                    season, phase, "2021-01-01", 1, "H", 2, "A")]

        with patch.object(stints, "get_games_for_season", side_effect=discover), \
                patch.object(stints, "process_game", side_effect=ValueError("network unavailable")), \
                patch("sys.argv", ["stints", "--seasons", "2020-21", "--include-playoffs", "--output-dir", str(output)]):
            with self.assertRaises(SystemExit):
                stints.main()
        inventory = pd.read_parquet(output / "discovered_games.parquet")
        self.assertEqual(set(inventory.game_id), {"0022000001", "0042000001"})
        self.assertEqual(len(pd.read_csv(output / "failures.csv")), 2)
        self.assertFalse((output / "nba_games.parquet").exists())

    def test_new_stints_fill_missing_starter_annotations(self):
        # A concatenated table keeps the old column, with nulls in fresh rows.
        rows = pd.DataFrame([dict(game_id=f"002200000{i}", stint_id=f"stint{i}",
            home_points=2, away_points=0, start_home_points=100, start_away_points=50,
            start_period=4, start_seconds_remaining=600, duration_seconds=60.,
            start_tenths=0, end_tenths=600, starters_on_court=2. if i == 1 else float("nan"),
            **{f"{side}_player_{j}_id": j + offset for side, offset in (("home", 0), ("away", 5))
               for j in range(1, 6)}) for i in (1, 2)])
        games = pd.DataFrame([dict(game_id=f"002200000{i}", season="2020-21",
            season_type="Regular Season", game_date="2021-01-01", split="train") for i in (1, 2)])
        roles = pd.DataFrame([dict(game_id=f"002200000{i}", player_id=j, is_starter=j <= (2 if i == 1 else 5))
                              for i in (1, 2) for j in range(1, 11)])
        with patch("project.data_pipeline.prepare.pd.read_parquet", side_effect=[rows, roles]):
            retained = select_stints(self.raw, games, 60., keep_all=False)
        self.assertEqual(retained.game_id.tolist(), ["0022000002"])
        self.assertEqual(retained.starters_on_court.tolist(), [5.])


class StintRetentionTests(unittest.TestCase):
    def setUp(self):
        self.raw = Path("unused_raw_directory")
        self.games = pd.DataFrame([dict(game_id="0022000001", season="2020-21",
            season_type="Regular Season", game_date="2021-01-01", split="train")])
        self.rows = pd.DataFrame([dict(game_id="0022000001", stint_id=f"stint{i}",
            home_points=home, away_points=away, start_home_points=100, start_away_points=50,
            start_period=4, start_seconds_remaining=600, duration_seconds=duration,
            start_tenths=i * 1200, end_tenths=i * 1200 + duration * 10,
            starters_on_court=starters,
            **{f"{side}_player_{j}_id": j + offset for side, offset in (("home", 0), ("away", 5))
               for j in range(1, 6)})
            for i, (duration, home, away, starters) in enumerate([
                (.1, 2, 0, 5), (30., 0, 0, 5), (45., 2, 0, 2), (120., 0, 2, 5)])])

    def test_default_retains_short_tied_and_garbage_time_stints(self):
        with patch("project.data_pipeline.prepare.pd.read_parquet", return_value=self.rows.copy()):
            retained = select_stints(self.raw, self.games)
        self.assertEqual(retained.stint_id.tolist(), self.rows.stint_id.tolist())
        self.assertEqual(retained.duration_seconds.tolist(), [.1, 30., 45., 120.])
        self.assertEqual(retained.target.tolist(), [1., .5, 1., 0.])
        self.assertEqual(retained.garbage_time.tolist(), [False, False, True, False])

    def test_missing_game_metadata_raises_instead_of_dropping_source_rows(self):
        self.rows.loc[0, "game_id"] = "unknown"
        with patch("project.data_pipeline.prepare.pd.read_parquet", return_value=self.rows):
            with self.assertRaisesRegex(ValueError, "Every source stint must have game metadata"):
                select_stints(self.raw, self.games)

    def test_invalid_source_stint_raises_instead_of_dropping_it(self):
        self.rows.loc[0, "duration_seconds"] = 0.
        with patch("project.data_pipeline.prepare.pd.read_parquet", return_value=self.rows):
            with self.assertRaisesRegex(ValueError, "Malformed source stints.*stint0"):
                select_stints(self.raw, self.games)


if __name__ == "__main__":
    unittest.main()
