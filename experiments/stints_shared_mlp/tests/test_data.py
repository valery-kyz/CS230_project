"""Check train-only identity fitting, score alignment, and exposure conversion."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_shared_mlp.data import (
    PLAYER_COLUMNS, build_vocabulary, check_audit_split_separation,
    check_split_separation, load_split, validate_vocabulary,
)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.arrays = dict(home=np.arange(45, dtype=np.float32).reshape(3, 5, 3),
                           away=np.ones((3, 5, 3), dtype=np.float32),
                           margin=np.array([-3., 0., 4.], dtype=np.float32),
                           duration_seconds=np.array([.1, 30., 180.], dtype=np.float32))
        self.audit = pd.DataFrame(dict(game_id=["game1", "game1", "game2"],
            stint_id=["stint1", "stint2", "stint1"], game_date=["2021-01-01"] * 2 + ["2021-01-02"],
            array_index=[0, 1, 2], split=["train"] * 3, home_points=[0, 0, 6], away_points=[3, 0, 2],
            duration_seconds=[.1, 30., 180.], start_period=[1, 4, 5], start_seconds_remaining=[720., 300., 150.],
            start_home_points=[0, 100, 120], start_away_points=[0, 70, 121], starters_on_court=[10., 0., 2.]))
        for index, column in enumerate(PLAYER_COLUMNS):
            self.audit[column] = index + 101
        self.audit["season"] = ["2020-21", "2021-22", "2022-23"]
        self.summary = dict(stint_policy="all", source_stints=3, retained_stints=3, excluded_stints=0,
                            counts={"train": {"examples": 3}})
        self.save()

    def save(self):
        np.savez(self.directory / "train.npz", **self.arrays)
        self.audit.to_parquet(self.directory / "train_audit.parquet", index=False)
        (self.directory / "summary.json").write_text(json.dumps(self.summary))

    def load(self):
        return load_split(self.directory, "train", build_vocabulary(self.directory), feature_count=3)

    def test_vocabulary_uses_training_players_only_and_is_season_independent(self):
        # There are intentionally no dev/test files. The same player ID appears
        # across different seasons but must retain one embedding identity.
        vocabulary = build_vocabulary(self.directory)
        self.assertEqual(vocabulary, {str(player): player - 100 for player in range(101, 111)})
        vocabulary_again = build_vocabulary(self.directory)
        self.assertEqual(vocabulary, vocabulary_again)
        split = load_split(self.directory, "train", vocabulary, feature_count=3)
        np.testing.assert_array_equal(split.features["home_ids"], [[1, 2, 3, 4, 5]] * 3)

    def test_preserves_scores_and_features_and_converts_seconds_to_minutes(self):
        split = self.load()
        self.assertEqual(len(split), 3)
        np.testing.assert_array_equal(split.target, [[0, 3], [0, 0], [6, 2]])
        np.testing.assert_array_equal(split.features["home_stats"], self.arrays["home"])
        np.testing.assert_allclose(split.features["minutes"][:, 0], [.1 / 60., .5, 3.])
        self.assertEqual(set(split.features), {"home_stats", "away_stats", "home_ids", "away_ids", "minutes"})
        for key, value in split.features.items():
            self.assertEqual(value.dtype, np.int32 if key.endswith("_ids") else np.float32)
        self.assertEqual(split.target.dtype, np.float32)

    def test_unseen_players_use_zero_without_expanding_vocabulary(self):
        vocabulary = build_vocabulary(self.directory)
        self.audit.loc[0, "away_player_5_id"] = 999
        self.save()
        split = load_split(self.directory, "train", vocabulary, feature_count=3)
        self.assertEqual(split.features["away_ids"][0, 4], 0)
        self.assertNotIn("999", vocabulary)
        self.assertEqual(len(vocabulary), 10)

    def test_invalid_player_ids_and_duplicate_lineups_are_rejected(self):
        for value in (0., -1., 1.5, np.nan, 2. ** 53, 102.):
            with self.subTest(value=value):
                self.audit["home_player_1_id"] = np.array([value, 101., 101.])
                self.save()
                with self.assertRaisesRegex(ValueError, "player ID"):
                    build_vocabulary(self.directory)

    def test_vocabulary_reserves_zero_and_requires_unique_contiguous_indices(self):
        for vocabulary in ({}, {"101": 0}, {"101": True}, {"101": 2},
                           {"101": 1, "102": 1}, {"0101": 1}, {"bad": 1}, {101: 1}):
            with self.subTest(vocabulary=vocabulary):
                with self.assertRaises(ValueError):
                    validate_vocabulary(vocabulary)

    def test_source_validation_rejects_invalid_scores_and_margins(self):
        vocabulary = build_vocabulary(self.directory)
        for value in (-1., .5, np.nan):
            with self.subTest(value=value):
                self.audit["home_points"] = np.array([value, 0., 6.])
                self.save()
                with self.assertRaises(ValueError):
                    load_split(self.directory, "train", vocabulary, feature_count=3)
        self.audit["home_points"] = [0, 0, 6]
        self.arrays["margin"][0] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "margin differs"):
            load_split(self.directory, "train", vocabulary, feature_count=3)

    def test_chronological_separation_rejects_shared_games_or_dates(self):
        train = self.load()
        dev = replace(train, split="dev", game_ids=np.array(["dev1", "dev1", "dev2"]),
                      dates=train.dates + np.timedelta64(30, "D"))
        check_split_separation(train, dev)
        with self.assertRaisesRegex(ValueError, "Games overlap"):
            check_split_separation(train, replace(dev, game_ids=train.game_ids))
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            check_split_separation(train, replace(dev, dates=train.dates))
        with self.assertRaisesRegex(ValueError, "targets and row assignments"):
            check_split_separation(replace(train, target=train.target[:1]))

    def test_explicit_inclusive_duration_filter_is_accepted_and_enforced(self):
        self.audit = self.audit.iloc[[2]].copy().reset_index(drop=True)
        self.audit["array_index"] = 0
        self.audit["duration_seconds"] = 60.
        self.arrays = {name: value[[2]] for name, value in self.arrays.items()}
        self.arrays["duration_seconds"][:] = 60.
        self.summary.update(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
                            filter_applies_to=["train", "dev", "test"], retained_stints=1,
                            excluded_stints=2, counts={"train": {"examples": 1}})
        self.save()
        split = self.load()
        self.assertEqual(len(split), 1)
        np.testing.assert_array_equal(split.features["minutes"], [[1.]])
        self.audit["duration_seconds"] = 59.9
        self.arrays["duration_seconds"][:] = 59.9
        self.save()
        with self.assertRaisesRegex(ValueError, "at least 60"):
            self.load()

    def test_random_policy_preserves_permutation_and_allows_shared_games(self):
        permutation = np.array([2, 0, 5, 1, 8, 3, 7, 6, 4], dtype="<i8")
        originals = []
        for block, name in enumerate(("train", "dev", "test")):
            audit = self.audit.copy()
            audit["game_id"] = [f"source{block}_{value}" for value in audit.game_id]
            audit["game_date"] = pd.to_datetime(audit.game_date).to_numpy(dtype="datetime64[ns]") + np.timedelta64(30 * block, "D")
            audit["source_split"] = name
            audit["source_array_index"] = np.arange(3)
            audit["source_row_index"] = block * 3 + np.arange(3)
            originals.append(audit)
        full = pd.concat(originals, ignore_index=True)
        self.summary.update(split_policy="random_stint_once", split_seed=43, shuffle_once=True,
                            split_manifest_id=hashlib.sha256(permutation.tobytes()).hexdigest(), training_order="fixed",
                            source_stints=9, retained_stints=9,
                            counts={name: {"examples": 3} for name in ("train", "dev", "test")})
        for block, name in enumerate(("train", "dev", "test")):
            rows = permutation[block * 3:(block + 1) * 3]
            audit = full.iloc[rows].reset_index(drop=True).copy()
            audit["split"] = name
            audit["array_index"] = np.arange(3)
            audit["shuffled_row_index"] = block * 3 + np.arange(3)
            audit.to_parquet(self.directory / f"{name}_audit.parquet", index=False)
            arrays = {key: np.concatenate([value] * 3, axis=0)[rows] for key, value in self.arrays.items()}
            np.savez(self.directory / f"{name}.npz", **arrays)
        (self.directory / "summary.json").write_text(json.dumps(self.summary))
        vocabulary = build_vocabulary(self.directory)
        splits = [load_split(self.directory, name, vocabulary, feature_count=3) for name in ("train", "dev", "test")]
        self.assertTrue(set(splits[0].game_ids) & set(splits[1].game_ids))
        np.testing.assert_array_equal(np.concatenate([split.source_row_indices for split in splits]), permutation)
        check_split_separation(*splits)
        check_audit_split_separation(self.directory)
        with self.assertRaisesRegex(ValueError, "Source rows overlap"):
            check_split_separation(splits[0], replace(splits[1], source_row_indices=splits[0].source_row_indices))


if __name__ == "__main__":
    unittest.main()
