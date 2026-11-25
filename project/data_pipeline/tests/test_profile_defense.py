"""Regression checks for ambiguous traded-player defensive query rows."""
from dataclasses import replace
import copy
from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from project.download.catalog import build_queries
from project.download.profiles import (SchemaError, cache_paths, collect, load_cached,
                                       normalize_table)
from project.data_pipeline.verify_raw import _validate_row_exclusions


class OptionalDefenseTests(unittest.TestCase):
    def setUp(self):
        self.query = build_queries(["2022-23"], ["Regular Season"], ["ptdef_overall"])[0]
        self.raw = pd.DataFrame({
            "PLAYER_ID": [1628969, 1628969, 2],
            "PLAYER_NAME": ["Traded player", "Traded player", "Other player"],
            "TEAM_ID": [1, 2, 3], "TEAM_ABBREVIATION": ["AAA", "BBB", "CCC"],
            "GP": [10, 20, 30], "D_FGM": [1., 2., 3.], "D_FGA": [2., 5., 6.],
            "D_FG_PCT": [.5, .4, .5],
        })

    def test_only_ambiguous_optional_defense_player_is_omitted(self):
        original = self.raw.copy(deep=True)
        audit = []
        normalized, descriptors, _ = normalize_table(self.raw, self.query, row_exclusions=audit)
        self.assertEqual(normalized.player_id.tolist(), [2])
        self.assertEqual(normalized.ptdef_overall_D_FG_PCT.tolist(), [.5])
        self.assertIn("ptdef_overall_D_FGM", descriptors)
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["player_id"], 1628969)
        self.assertEqual(audit[0]["query_hash"], self.query.query_hash)
        self.assertEqual(audit[0]["raw_row_count"], 2)
        self.assertEqual(audit[0]["team_values"]["TEAM_ID"], ["1", "2"])
        pd.testing.assert_frame_equal(self.raw, original)

    def test_required_and_position_queries_remain_strict(self):
        with self.assertRaisesRegex(SchemaError, "Ambiguous multi-team"):
            normalize_table(self.raw, replace(self.query, required=True))
        position = build_queries(["2022-23"], ["Regular Season"], ["positions"])[0]
        with self.assertRaisesRegex(SchemaError, "Ambiguous multi-team"):
            normalize_table(self.raw, position)

    def test_unique_all_team_aggregate_is_preserved(self):
        totals = self.raw.iloc[[0]].copy()
        totals["TEAM_ID"], totals["TEAM_ABBREVIATION"] = 0, "TOT"
        totals["D_FG_PCT"] = .4321
        audit = []
        normalized, _, _ = normalize_table(pd.concat([self.raw, totals], ignore_index=True), self.query,
                                            row_exclusions=audit)
        self.assertEqual(normalized.loc[normalized.player_id.eq(1628969), "ptdef_overall_D_FG_PCT"].item(), .4321)
        self.assertEqual(audit, [])

    def test_wholly_ambiguous_dataset_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "no unambiguous"):
            normalize_table(self.raw.iloc[:2], self.query)

    def test_exclusions_survive_across_seasons_and_cached_reassembly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, cache = root / "profiles", root / "cache"
            core = pd.DataFrame({"PLAYER_ID": [1628969, 2], "PLAYER_NAME": ["Traded player", "Other player"],
                                 "TEAM_ID": [0, 3], "GP": [30, 30], "MIN": [20., 25.], "PTS": [10., 12.]})

            def fetch(query, timeout):
                return self.raw.copy() if query.group == "ptdef" else core.copy()

            options = dict(seasons=["2021-22", "2022-23"], season_types=["Regular Season"],
                           output_dir=output, cache_dir=cache, families=["core", "ptdef_overall"],
                           isolated_root=root, delay=0., today=date(2026, 11, 14))
            report = collect(**options, fetcher=fetch)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["failure_count"], 0)
            self.assertEqual(report["source_row_exclusion_count"], 2)
            audit = json.loads((output / "source_row_exclusions.json").read_text())
            manifest = json.loads((output / "feature_manifest.json").read_text())
            self.assertEqual(audit, report["source_row_exclusions"])
            self.assertEqual(audit, manifest["source_row_exclusions"])
            self.assertEqual(_validate_row_exclusions(profiles=pd.read_parquet(output / "profiles.parquet"),
                manifest=manifest, collection=report, audit_path=output / "source_row_exclusions.json"), audit)
            self.assertEqual({row["season"] for row in audit}, {"2021-22", "2022-23"})
            profiles = pd.read_parquet(output / "profiles.parquet")
            affected = profiles.player_id.eq(1628969)
            self.assertEqual(len(profiles), 4)
            self.assertTrue(profiles.loc[affected, "ptdef_overall_D_FG_PCT"].isna().all())
            self.assertTrue(profiles.loc[affected, "base_pg_PTS"].notna().all())
            self.assertFalse(profiles.loc[affected, "meta_profile_complete"].any())
            self.assertTrue(profiles.loc[affected, "meta_primary_complete"].all())
            self.assertTrue(np.array_equal(profiles.loc[~affected, "ptdef_overall_D_FG_PCT"], [.5, .5]))
            fabricated = profiles.copy()
            fabricated.loc[affected, "ptdef_overall_D_FG_PCT"] = .45
            with self.assertRaisesRegex(ValueError, "must remain missing"):
                _validate_row_exclusions(fabricated, manifest, report, output / "source_row_exclusions.json")
            mismatched = copy.deepcopy(manifest)
            mismatched["source_row_exclusion_count"] += 1
            with self.assertRaisesRegex(ValueError, "count disagrees"):
                _validate_row_exclusions(profiles, mismatched, report, output / "source_row_exclusions.json")
            required = copy.deepcopy(manifest)
            required["families"]["ptdef_overall"]["required"] = True
            with self.assertRaisesRegex(ValueError, "proven optional defense"):
                _validate_row_exclusions(profiles, required, report, output / "source_row_exclusions.json")
            pd.testing.assert_frame_equal(load_cached(cache, self.query), self.raw)
            table, _ = cache_paths(cache, self.query)
            before = table.read_bytes()

            def no_network(*args):
                self.fail("A complete cache rerun must not request data")

            retry = collect(**options, offline=True, fetcher=no_network)
            self.assertEqual(retry["network_requests"], 0)
            self.assertEqual(retry["source_row_exclusions"], audit)
            self.assertEqual(table.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
