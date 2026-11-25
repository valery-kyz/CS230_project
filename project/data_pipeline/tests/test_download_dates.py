"""Mixed-date regressions when extending existing stint and box-score masters."""
from datetime import date
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from project.download.stints import normalize_game_dates, safe_write_parquet, save_master_incrementally


class DownloadDateTests(unittest.TestCase):
    def test_mixed_metadata_dates_are_normalized_without_mutating_caller(self):
        frame = pd.DataFrame({"game_date": [pd.Timestamp("2024-01-02"), "2020-12-22", date(2021, 1, 1)]})
        original = frame.copy(deep=True)
        result = normalize_game_dates(frame)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.game_date))
        self.assertEqual(result.game_date.dt.strftime("%Y-%m-%d").tolist(),
                         ["2024-01-02", "2020-12-22", "2021-01-01"])
        pd.testing.assert_frame_equal(frame, original)

    def test_append_to_timestamp_stint_masters_sorts_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stints, games = root / "stints.parquet", root / "games.parquet"
            old_date = pd.Timestamp("2024-01-02")
            pd.DataFrame([dict(stint_id="old_000", game_id="0022300001", start_tenths=0,
                               game_date=old_date)]).to_parquet(stints, index=False)
            pd.DataFrame([dict(game_id="0022300001", game_date=old_date)]).to_parquet(games, index=False)
            new = pd.DataFrame([dict(stint_id="new_000", game_id="0022000001", start_tenths=0,
                                     game_date="2020-12-22")])
            summary = dict(game_id="0022000001", game_date="2020-12-22")
            for _ in range(2):
                save_master_incrementally([new], [summary], stints, games)
            for path in (stints, games):
                actual = pd.read_parquet(path)
                self.assertEqual(actual.game_id.tolist(), ["0022000001", "0022300001"])
                self.assertTrue(pd.api.types.is_datetime64_any_dtype(actual.game_date))
                self.assertTrue(actual.game_date.is_monotonic_increasing)

    def test_boxscore_style_string_baseline_and_timestamp_append_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "player_game_stats.parquet"
            old = pd.DataFrame([dict(game_id="0022300001", player_id=1, game_date="2024-01-02")])
            new = pd.DataFrame([dict(game_id="0022000001", player_id=2, game_date=pd.Timestamp("2020-12-22"))])
            mixed = pd.concat([old, new], ignore_index=True)
            safe_write_parquet(mixed, path)
            saved = pd.read_parquet(path)
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(saved.game_date))
            self.assertEqual(saved.game_date.dt.strftime("%Y-%m-%d").tolist(), ["2024-01-02", "2020-12-22"])
            self.assertEqual(saved.game_id.tolist(), mixed.game_id.tolist())

    def test_invalid_or_missing_dates_preserve_existing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "games.parquet"
            safe_write_parquet(pd.DataFrame({"game_date": ["2024-01-02"]}), path)
            original = path.read_bytes()
            for value in ("not a date", None):
                with self.assertRaises(ValueError):
                    safe_write_parquet(pd.DataFrame({"game_date": [value]}), path)
                self.assertEqual(path.read_bytes(), original)

    def test_raw_endpoint_cache_without_canonical_date_retains_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rotation.parquet"
            raw = pd.DataFrame({"GAME_ID": ["0022000001"], "IN_TIME_REAL": [0.]})
            safe_write_parquet(raw, path)
            pd.testing.assert_frame_equal(pd.read_parquet(path), raw)


if __name__ == "__main__":
    unittest.main()
