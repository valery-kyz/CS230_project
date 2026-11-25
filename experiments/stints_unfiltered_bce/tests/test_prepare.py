"""Data-contract checks for the unfiltered, random-stint experiment."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce.prepare import prepare, split_indices


def fixture(project, count=14):
    raw = project / "data/raw"
    (raw / "stints").mkdir(parents=True)
    (raw / "profiles").mkdir()
    candidates = ["metric"] + [f"feature_{i}" for i in range(589)] + ["POSITION_G", "POSITION_F"]
    names = candidates[:503] + candidates[-2:] + ["has_season_profile", "season_stats_missing_fraction"]
    plan = dict(feature_names=names, source_feature_names=candidates, missing_fraction_denominator=len(candidates))
    (project / "data/feature_plan.json").write_text(json.dumps(plan))
    players = np.arange(1, 16)
    profiles = pd.DataFrame(dict(season=["2025-26"] * 15, season_type=["Regular Season"] * 15,
                                 player_id=players, **{name: np.ones(15) for name in candidates}))
    profiles["metric"] = players.astype(float)
    profiles["POSITION_G"] = players % 2
    profiles["POSITION_F"] = 1 - profiles.POSITION_G
    profiles.to_parquet(raw / "profiles/profiles.parquet", index=False)
    manifest = dict(feature_timing="same_season_final", features={"metric": {"kind": "physical"}})
    (raw / "profiles/feature_manifest.json").write_text(json.dumps(manifest))
    games = pd.DataFrame(dict(game_id=["g1"], season=["2025-26"], season_type=["Regular Season"],
                              game_date=pd.to_datetime(["2026-01-01"])))
    games.to_parquet(raw / "stints/nba_games.parquet", index=False)
    rows = pd.DataFrame(dict(game_id=["g1"] * count, stint_id=[f"s{i}" for i in range(count)],
                             duration_seconds=np.linspace(.1, 90., count), home_points=np.arange(count) % 3,
                             away_points=np.ones(count, dtype=int), garbage_time=np.arange(count) % 2 == 0))
    for side, offset in (("home", 0), ("away", 5)):
        for i in range(1, 6):
            rows[f"{side}_player_{i}_id"] = offset + i
    rows.to_parquet(raw / "stints/nba_5v5_stints.parquet", index=False)
    return rows, profiles


class PreparationTests(unittest.TestCase):
    def test_all_rows_targets_and_shared_game_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, _ = fixture(root / "source")
            output = root / "prepared"
            summary = prepare(output, root / "source")
            self.assertEqual(summary["retained_stints"], len(original))
            self.assertEqual(summary["excluded_stints"], 0)
            self.assertGreater(summary["tie_stints"], 0)
            self.assertGreater(summary["short_stints_under_60"], 0)
            self.assertGreater(summary["source_garbage_time_stints"], 0)
            expected = np.sign(original.home_points - original.away_points).to_numpy() * .5 + .5
            for seed in (42, 43, 44):
                directory = output / f"seed_{seed}"
                seen = []
                for split in ("train", "dev", "test"):
                    with np.load(directory / f"{split}.npz") as arrays:
                        self.assertEqual(set(arrays.files), {"home_indices", "away_indices", "target", "row_indices"})
                        np.testing.assert_array_equal(arrays["target"], expected[arrays["row_indices"]])
                        self.assertEqual(arrays["home_indices"].shape, (len(arrays["target"]), 5))
                        self.assertEqual(arrays["home_indices"].dtype, np.dtype("int64"))
                        seen.extend(arrays["row_indices"].tolist())
                self.assertEqual(sorted(seen), list(range(len(original))))
                assignments = pd.read_parquet(directory / "split_assignments.parquet")
                self.assertEqual(assignments.game_id.nunique(), 1)
                self.assertEqual(assignments.split.nunique(), 3)
                normalized = np.load(directory / "profiles.npy")
                self.assertEqual(normalized.shape[1], 507)
                self.assertTrue(np.isfinite(normalized).all())
                self.assertTrue(np.isin(normalized[:, -2], [0, 1]).all())

    def test_splits_are_reproducible_and_different(self):
        for seed in (42, 43, 44):
            first, again = split_indices(101, seed), split_indices(101, seed)
            for split in first:
                np.testing.assert_array_equal(first[split], again[split])
            self.assertEqual([len(v) for v in first.values()], [70, 15, 16])
            np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(101))
        self.assertFalse(np.array_equal(split_indices(101, 42)["train"], split_indices(101, 43)["train"]))

    def test_held_out_profile_cannot_change_preprocessing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "source"
            rows, profiles = fixture(project)
            held_out = split_indices(len(rows), 42)["dev"][0]
            for i in range(1, 6):
                rows.loc[held_out, f"home_player_{i}_id"] = i + 10
            path = project / "data/raw/stints/nba_5v5_stints.parquet"
            rows.to_parquet(path, index=False)
            first = root / "first"
            prepare(first, project, seeds=(42,))
            profiles.loc[profiles.player_id.eq(11), "metric"] = 1e12
            profiles.to_parquet(project / "data/raw/profiles/profiles.parquet", index=False)
            second = root / "second"
            prepare(second, project, seeds=(42,))
            state = json.loads((first / "seed_42/preprocessing.json").read_text())
            self.assertEqual(state, json.loads((second / "seed_42/preprocessing.json").read_text()))
            self.assertEqual(state["clip_percentiles"], [3., 97.])
            np.testing.assert_allclose(state["clipping_bounds"]["metric"], np.percentile(np.arange(1, 11), [3, 97]))
            self.assertEqual(state["training_unique_profiles"], 10)
            np.testing.assert_allclose(state["centers"][0], 5.5)

    def test_missing_profile_is_imputed_without_removing_stints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "source"
            original, profiles = fixture(project)
            profiles.loc[profiles.player_id.ne(10)].to_parquet(project / "data/raw/profiles/profiles.parquet", index=False)
            output = root / "prepared"
            summary = prepare(output, project, seeds=(42,))
            self.assertEqual(summary["retained_stints"], len(original))
            keys = pd.read_parquet(output / "profile_keys.parquet")
            index = keys.loc[keys.player_id.eq(10), "profile_index"].item()
            normalized = np.load(output / "seed_42/profiles.npy")
            self.assertEqual(normalized[index, -2], 0.)
            raw_values = np.load(output / "raw_profiles.npy")
            self.assertEqual(raw_values[index, -1], 1.)
            state = json.loads((output / "seed_42/preprocessing.json").read_text())
            self.assertEqual(state["fixed_ranges"], {})
            name = "season_stats_missing_fraction"
            lower, upper = state["clipping_bounds"][name]
            expected = (np.clip(1., lower, upper) - state["centers"][-1]) / state["scales"][-1]
            np.testing.assert_allclose(normalized[index, -1], expected)
            self.assertTrue(np.isfinite(normalized[index]).all())

    def test_malformed_stint_raises_instead_of_being_filtered(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "source"
            rows, _ = fixture(project)
            rows.loc[0, "home_player_1_id"] = 0
            rows.to_parquet(project / "data/raw/stints/nba_5v5_stints.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "ten distinct positive"):
                prepare(root / "prepared", project)
            self.assertFalse((root / "prepared").exists())


if __name__ == "__main__":
    unittest.main()
