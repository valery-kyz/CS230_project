"""Source-quality exclusions must be proven from cached rotation responses."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from project.data_pipeline.verify_raw import audit_rotation_exclusions


class RotationExclusionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name)
        self.game_id = "0022000002"
        self.directory = self.raw / "stints/cache/2020-21"
        self.directory.mkdir(parents=True)
        self.games = pd.DataFrame({"game_id": ["0022000001"]})
        self.discovered = pd.DataFrame([dict(game_id=game, season="2020-21", season_type="Regular Season",
            game_date="2021-01-01", home_team_id=101, away_team_id=202) for game in ("0022000001", self.game_id)])
        self.home = self.directory / f"{self.game_id}_rotation_home.parquet"
        self.away = self.directory / f"{self.game_id}_rotation_away.parquet"
        self.pbp = self.directory / f"{self.game_id}_pbp.parquet"
        self.failures = self.raw / "stints/failures.csv"
        self.write_rotation(self.home, 101, 4)
        self.write_rotation(self.away, 202, 5)
        pd.DataFrame({"clock": ["PT12M00.00S"], "period": [1]}).to_parquet(self.pbp, index=False)
        self.write_failure(self.game_id, "No valid exact 5-vs-5 intervals reconstructed")

    def write_rotation(self, path, team, count):
        pd.DataFrame([dict(TEAM_ID=team, PERSON_ID=team * 10 + i, PLAYER_FIRST="Player", PLAYER_LAST=str(i),
            IN_TIME_REAL=0., OUT_TIME_REAL=28800.) for i in range(count)]).to_parquet(path, index=False)

    def write_failure(self, game_id, error):
        pd.DataFrame([dict(game_id=game_id, error=error)]).to_csv(self.failures, index=False)

    def test_unreconstructable_game_is_audited_without_editing_source(self):
        paths = [self.home, self.away, self.pbp, self.failures]
        before = {str(path): path.read_bytes() for path in paths}
        result = audit_rotation_exclusions(self.raw, self.games, self.discovered)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["game_id"], self.game_id)
        self.assertEqual(result[0]["scope"], "shared_whole_game_and_stint_cohort")
        self.assertEqual(len(result[0]["cache_sha256"]), 3)
        self.assertEqual(before, {str(path): path.read_bytes() for path in paths})

    def test_reconstructable_game_cannot_be_excluded(self):
        self.write_rotation(self.home, 101, 5)
        with self.assertRaisesRegex(ValueError, "now yield valid stints"):
            audit_rotation_exclusions(self.raw, self.games, self.discovered)

    def test_network_error_cannot_be_reclassified_as_source_exclusion(self):
        self.write_failure(self.game_id, "HTTP timeout")
        with self.assertRaisesRegex(ValueError, "Only proven rotation"):
            audit_rotation_exclusions(self.raw, self.games, self.discovered)

    def test_unmatched_failure_report_blocks_exclusion(self):
        self.write_failure("0022000001", "No valid exact 5-vs-5 intervals reconstructed")
        with self.assertRaisesRegex(ValueError, "exactly match"):
            audit_rotation_exclusions(self.raw, self.games, self.discovered)

    def test_incomplete_cache_blocks_exclusion(self):
        self.pbp.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete source caches"):
            audit_rotation_exclusions(self.raw, self.games, self.discovered)


if __name__ == "__main__":
    unittest.main()
