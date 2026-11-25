"""Game isolation, chronology and temporal feature integrity checks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce.prepare import load_all_stints
from experiments.stints_unfiltered_bce.tests.test_prepare import fixture as source_fixture
from experiments.stints_game_split_vq32.prepare import (
    FEATURE_TIMING, load_cohort, prepare, previous_season, split_games,
)


def fixture(root):
    project = root / "source"
    rows, profiles = source_fixture(project, count=20)
    raw = project / "data/raw"
    rows["game_id"] = [f"g{i // 2:02d}" for i in range(20)]
    rows["home_team_id"], rows["away_team_id"] = 100, 200
    for i in range(1, 6):
        rows.loc[rows.game_id.isin(["g08", "g09"]), f"home_player_{i}_id"] = i + 10
    rows.to_parquet(raw / "stints/nba_5v5_stints.parquet", index=False)
    games = pd.DataFrame(dict(game_id=[f"g{i:02d}" for i in range(10)],
        season=["2025-26"] * 10, season_type=["Regular Season"] * 10,
        game_date=pd.date_range("2026-01-01", periods=10)))
    games.to_parquet(raw / "stints/nba_games.parquet", index=False)
    prior = profiles.copy()
    prior["season"] = "2024-25"
    profiles["metric"] = 1e8
    pd.concat([prior, profiles], ignore_index=True).to_parquet(raw / "profiles/profiles.parquet", index=False)
    audit = load_all_stints(raw)
    cohort = root / "cohort.parquet"
    audit.to_parquet(cohort, index=False)
    return dict(cohort_path=cohort, raw_dir=raw, plan_path=project / "data/feature_plan.json")


class GameSplitPreparationTests(unittest.TestCase):
    def test_whole_games_targets_and_cohort_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = fixture(root)
            output = root / "data"
            summary = prepare(output, seeds=(42, 43), **args)
            self.assertEqual(summary["source_stints"], 20)
            self.assertEqual(summary["excluded_stints"], 0)
            original = pd.read_parquet(args["cohort_path"])
            for policy in ("random_game", "chronological_game"):
                for seed in (42, 43):
                    directory = output / policy / f"seed_{seed}"
                    assignments = pd.read_parquet(directory / "split_assignments.parquet")
                    self.assertTrue(assignments.groupby("game_id").split.nunique().eq(1).all())
                    seen = []
                    for split in ("train", "dev", "test"):
                        with np.load(directory / f"{split}.npz") as archive:
                            self.assertEqual(set(archive.files), {"home_indices", "away_indices", "target", "row_indices"})
                            positions = archive["row_indices"]
                            seen.extend(positions.tolist())
                            np.testing.assert_array_equal(archive["target"], original.target.to_numpy()[positions])
                    self.assertEqual(sorted(seen), list(range(20)))
                    manifest = json.loads((directory / "feature_manifest.json").read_text())
                    self.assertEqual(manifest["feature_timing"], FEATURE_TIMING)
                    values = np.load(directory / "profiles.npy")
                    self.assertEqual(values.shape[1], 507)
                    self.assertTrue(np.isfinite(values).all())
            first = pd.read_parquet(output / "chronological_game/seed_42/split_assignments.parquet")
            second = pd.read_parquet(output / "chronological_game/seed_43/split_assignments.parquet")
            np.testing.assert_array_equal(first.split, second.split)
            for left, right in (("train", "dev"), ("dev", "test")):
                self.assertLess(first.loc[first.split.eq(left), "game_date"].max(),
                                first.loc[first.split.eq(right), "game_date"].min())
            with self.assertRaisesRegex(ValueError, "fresh output"):
                prepare(output, seeds=(42,), **args)

    def test_random_reproducibility_and_whole_date_boundaries(self):
        rows = pd.DataFrame({"game_id": [f"g{i:02d}" for i in range(30)],
                             "game_date": np.repeat(pd.date_range("2026-01-01", periods=10), 3)})
        first = split_games(rows, "random_game", 42)
        repeated = split_games(rows, "random_game", 42)
        different = split_games(rows, "random_game", 43)
        for split in first:
            np.testing.assert_array_equal(first[split], repeated[split])
        self.assertFalse(np.array_equal(first["train"], different["train"]))
        chronological = split_games(rows, "chronological_game", 42)
        for left, right in (("train", "dev"), ("dev", "test")):
            self.assertLess(rows.iloc[chronological[left]].game_date.max(), rows.iloc[chronological[right]].game_date.min())
        for split in chronological:
            np.testing.assert_array_equal(chronological[split], split_games(rows, "chronological_game", 44)[split])

    def test_only_prior_profiles_and_train_profiles_fit_preprocessor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = fixture(root)
            first = root / "first"
            prepare(first, seeds=(42,), **args)
            path = args["raw_dir"] / "profiles/profiles.parquet"
            profiles = pd.read_parquet(path)
            profiles.loc[profiles.season.eq("2025-26"), "metric"] = 1e12
            profiles.loc[profiles.season.eq("2024-25") & profiles.player_id.eq(11), "metric"] = 1e12
            profiles.to_parquet(path, index=False)
            second = root / "second"
            prepare(second, seeds=(42,), **args)
            state = json.loads((first / "chronological_game/seed_42/preprocessing.json").read_text())
            again = json.loads((second / "chronological_game/seed_42/preprocessing.json").read_text())
            self.assertEqual(state, again)
            self.assertEqual(state["training_unique_profiles"], 10)
            self.assertEqual(state["clip_percentiles"], [3., 97.])
            self.assertEqual(state["fixed_ranges"], {})
            np.testing.assert_allclose(state["centers"][0], 5.5)
            np.testing.assert_allclose(state["clipping_bounds"]["metric"], np.percentile(np.arange(1, 11), [3, 97]))
            keys = pd.read_parquet(first / "chronological_game/profile_keys.parquet")
            self.assertEqual(set(keys.season), {"2024-25"})
            self.assertEqual(set(keys.season_type), {"Regular Season"})
            raw = np.load(first / "chronological_game/raw_profiles.npy")
            self.assertLess(raw[:, 0].max(), 100)

    def test_missing_prior_player_is_kept_and_imputed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = fixture(root)
            path = args["raw_dir"] / "profiles/profiles.parquet"
            profiles = pd.read_parquet(path)
            profiles.loc[~(profiles.season.eq("2024-25") & profiles.player_id.eq(10))].to_parquet(path, index=False)
            output = root / "data"
            summary = prepare(output, seeds=(42,), **args)
            self.assertEqual(summary["retained_stints"], 20)
            self.assertEqual(summary["previous_season_missing_profiles"], 1)
            keys = pd.read_parquet(output / "chronological_game/profile_keys.parquet")
            index = keys.loc[keys.player_id.eq(10), "profile_index"].item()
            self.assertFalse(keys.loc[index, "has_season_profile"])
            raw = np.load(output / "chronological_game/raw_profiles.npy")
            self.assertEqual(raw[index, -2], 0.)
            self.assertEqual(raw[index, -1], 1.)
            values = np.load(output / "chronological_game/seed_42/profiles.npy")
            self.assertTrue(np.isfinite(values[index]).all())
            counts = summary["policies"]["chronological_game"]["seeds"]["42"]["counts"]
            self.assertGreater(counts["train"]["missing_profile_slots"], 0)

    def test_corrupt_labels_dates_and_seasons_raise(self):
        self.assertEqual(previous_season("2023-24"), "2022-23")
        with self.assertRaises(ValueError):
            previous_season("2023-25")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = fixture(root)
            rows = pd.read_parquet(args["cohort_path"])
            rows.loc[0, "target"] = 0 if rows.loc[0, "target"] != 0 else 1
            rows.to_parquet(args["cohort_path"], index=False)
            with self.assertRaisesRegex(ValueError, "labels disagree"):
                load_cohort(args["cohort_path"])
            rows["target"] = np.sign(rows.home_points - rows.away_points) * .5 + .5
            rows["game_date"] = pd.to_datetime("2024-01-01")
            rows.to_parquet(args["cohort_path"], index=False)
            with self.assertRaisesRegex(ValueError, "dates must fall"):
                load_cohort(args["cohort_path"])


if __name__ == "__main__":
    unittest.main()
