"""Tiny streamed rebuilds preserve source files and all nonplayer data."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

from experiments.stints_attention_regression import rebuild_features as rebuild


class RebuildFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.data, self.raw, self.output = root / "original", root / "raw", root / "corrected"
        self.data.mkdir()
        (self.raw / "profiles").mkdir(parents=True)
        self.names = ["advanced_sp_work_NET_RATING", "track_drives_DRIVE_PTS_PCT", "has_season_profile"]
        self.plan = root / "feature_plan.json"
        self.plan.write_text(json.dumps({"feature_names": self.names, "source_feature_names": self.names[:2]}))
        self.vectors, self.audits, counts, raw_profiles = {}, {}, {}, []
        for split, year, offset in (("train", 2020, 0), ("dev", 2021, 10), ("test", 2022, 20)):
            season = f"{year}-{str(year + 1)[-2:]}"
            for player in range(offset + 1, offset + 11):
                key = (season, "Regular Season", player)
                self.vectors[key] = np.array([-player, player + .5, 1.], dtype=np.float32)
                raw_profiles.append(dict(season=season, season_type="Regular Season", player_id=player,
                                         **{self.names[0]: -player, self.names[1]: 1.5}))
            audit = pd.DataFrame(dict(game_id=[f"game{year}"] * 2, stint_id=["stint1", "stint2"],
                game_date=[f"{year + 1}-01-01"] * 2, split=[split] * 2, season=[season] * 2,
                season_type=["Regular Season"] * 2, array_index=[0, 1], home_points=[0, 0], away_points=[2, 0],
                duration_seconds=[.1, 45.]))
            for side, extra in (("home", 0), ("away", 5)):
                for i in range(1, 6):
                    audit[f"{side}_player_{i}_id"] = [offset + extra + i, offset + extra + 6 - i]
            audit.to_parquet(self.data / f"{split}_audit.parquet", index=False)
            self.audits[split] = audit
            np.savez_compressed(self.data / f"{split}.npz", home=np.full((2, 5, 3), 7., np.float32),
                away=np.full((2, 5, 3), 8., np.float32), context=np.array([[1., .5], [-1., .75]], np.float32),
                margin=np.array([-2., 0.], np.float32), target=np.array([0., .5], np.float32),
                duration_seconds=np.array([.1, 45.], np.float32))
            counts[split] = {"examples": 2, "games": 1}
        pd.DataFrame(raw_profiles).to_parquet(self.raw / "profiles/profiles.parquet", index=False)
        metadata = {self.names[0]: dict(family="advanced", metric="sp_work_NET_RATING", kind="count", unit="per_game"),
                    self.names[1]: dict(family="track_drives", metric="DRIVE_PTS_PCT", kind="percentage", unit="fraction")}
        (self.raw / "profiles/feature_manifest.json").write_text(json.dumps({"features": metadata, "feature_timing": "same_season_final"}))
        self.old_state = dict(feature_names=self.names, training_unique_profiles=10,
            impute_values=[0., 0., 1.], centers=[0., 0., 0.], scales=[1., 1., 1.],
            observed_counts=[5, 5, 10], missing_counts=[5, 5, 0], clipping_bounds={self.names[0]: [0., 1.]})
        self.new_state = copy.deepcopy(self.old_state)
        self.new_state.update(impute_values=[-5., 1.5, 1.], centers=[-5., 1.5, 0.],
                              observed_counts=[10, 10, 10], missing_counts=[0, 0, 0])
        (self.data / "preprocessing.json").write_text(json.dumps(self.old_state))
        (self.data / "feature_manifest.json").write_text(json.dumps({"feature_names": self.names,
            "feature_count": 3, "target": "legacy win/tie/loss outcome", "feature_timing": "same_season_final"}))
        (self.data / "summary.json").write_text(json.dumps({"stint_policy": "all", "excluded_stints": 0,
            "source_stints": 6, "retained_stints": 6, "training_unique_profiles": 10, "counts": counts}))
        self.patch_plan = patch.object(rebuild, "FEATURE_PLAN", self.plan)
        self.patch_plan.start()
        self.addCleanup(self.patch_plan.stop)

    def run_rebuild(self):
        with patch.object(rebuild, "profile_vectors", return_value=(self.vectors, self.new_state)) as fit:
            result = rebuild.run(self.data, self.raw, self.output, chunk_rows=1)
        self.assertEqual(len(fit.call_args.args[1]), 30)
        self.assertEqual(len(fit.call_args.args[2]), 10)
        return result

    def test_streams_player_arrays_and_preserves_every_other_npy_and_audit_byte(self):
        before = {str(path): path.read_bytes() for root in (self.data, self.raw) for path in root.rglob("*") if path.is_file()}
        report = self.run_rebuild()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["retained_stints"], 6)
        self.assertEqual(report["excluded_stints"], 0)
        self.assertTrue(report["source_files_unchanged"])
        for split, audit in self.audits.items():
            with np.load(self.output / f"{split}.npz", allow_pickle=False) as arrays:
                for side in ("home", "away"):
                    expected = [[self.vectors[(row.season, row.season_type, int(row[f"{side}_player_{i}_id"]))]
                                 for i in range(1, 6)] for _, row in audit.iterrows()]
                    np.testing.assert_array_equal(arrays[side], expected)
            with zipfile.ZipFile(self.data / f"{split}.npz") as old, zipfile.ZipFile(self.output / f"{split}.npz") as new:
                self.assertEqual(old.namelist(), new.namelist())
                for name in old.namelist():
                    if name not in {"home.npy", "away.npy"}:
                        self.assertEqual(old.read(name), new.read(name))
            self.assertEqual((self.data / f"{split}_audit.parquet").read_bytes(),
                             (self.output / f"{split}_audit.parquet").read_bytes())
        for path, expected in before.items():
            self.assertEqual(Path(path).read_bytes(), expected)
        manifest = json.loads((self.output / "feature_manifest.json").read_text())
        self.assertEqual(manifest["target"], "legacy win/tie/loss outcome")
        self.assertEqual(manifest["cleaning_version"], "profiles_v2")
        self.assertEqual(manifest["source_metadata_corrections"][self.names[0]]["after"]["kind"], "rate")
        self.assertEqual(json.loads((self.output / "preprocessing.json").read_text()), self.new_state)

    def test_existing_destination_is_preserved(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            self.run_rebuild()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_bad_margin_alignment_fails_before_creating_output(self):
        path = self.data / "train.npz"
        with np.load(path) as saved:
            arrays = {name: saved[name] for name in saved.files}
        arrays["margin"] = np.array([5., 0.], np.float32)
        np.savez_compressed(path, **arrays)
        with self.assertRaisesRegex(ValueError, "margin differs from audit"):
            self.run_rebuild()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
