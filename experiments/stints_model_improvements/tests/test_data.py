"""Check pre-stint context values, held-out outcome exclusion and row alignment."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_model_improvements import data


class ContextTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audit = pd.DataFrame(dict(
            game_id=["game1", "game1", "game2", "game3", "game4"],
            stint_id=["stint1", "stint2", "stint1", "stint1", "stint1"],
            array_index=np.arange(5), start_home_points=[0, 100, 120, 130, 30],
            start_away_points=[0, 80, 124, 130, 26], start_period=[1, 4, 5, 6, 2],
            start_seconds_remaining=[720., 300., 150., 300., 0.],
            starters_on_court=[10, 5, 2, 0, 8],
            elapsed_game_minutes=[0., 43., 50.5, 53., 24.],
            score_margin_at_start=[0, 20, -4, 0, 4],
            # These fields are deliberately invalid: context must never load them.
            home_points=[-999.] * 5, away_points=[np.nan] * 5,
            margin=[np.nan] * 5, target=[np.nan] * 5, duration_seconds=[-1.] * 5))
        self.save()

    def save(self):
        self.audit.to_parquet(self.root / "train_audit.parquet", index=False)

    def split(self):
        features = dict(home_stats=np.zeros((5, 5, 3), np.float32),
            away_stats=np.ones((5, 5, 3), np.float32), home_ids=np.ones((5, 5), np.int32),
            away_ids=np.full((5, 5), 2, np.int32), minutes=np.ones((5, 1), np.float32))
        return data.ScoringSplit(features=features, target=np.zeros((5, 2), np.float32),
            game_ids=self.audit.game_id.to_numpy(), stint_ids=self.audit.stint_id.to_numpy(),
            dates=np.full(5, np.datetime64("2021-01-01")), split="train")

    def test_normalizes_regulation_and_overtime_and_interactions(self):
        result = data.load_context(self.root, "train")
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (5, 6))
        margin = np.array([0., 1., -.2, 0., .2])
        elapsed = np.array([0., 43 / 48, 50.5 / 48, 53 / 48, .5])
        starters = np.array([1., .5, .2, 0., .8])
        expected = np.column_stack((margin, elapsed, starters, [0, 1, 1, 1, 0],
                                    margin * elapsed, margin * (1 - starters)))
        np.testing.assert_allclose(result, expected, atol=1e-7)
        self.assertEqual(len(data.CONTEXT_NAMES), 6)

    def test_load_context_reads_no_completed_stint_outcomes(self):
        original = pd.read_parquet
        read_columns = []

        def guarded(path, *args, **kwargs):
            columns = kwargs.get("columns")
            self.assertIsNotNone(columns)
            forbidden = {"home_points", "away_points", "margin", "target", "duration_seconds", "end_tenths"}
            self.assertFalse(forbidden.intersection(columns))
            read_columns.append(columns)
            return original(path, *args, **kwargs)

        with patch.object(pd, "read_parquet", side_effect=guarded):
            result = data.load_context(self.root, "train")
        self.assertEqual(len(read_columns), 1)
        self.assertTrue(np.isfinite(result).all())

    def test_attachment_preserves_large_array_references_and_source_features(self):
        original = self.split()
        attached = data.attach_context(original, self.root)
        self.assertNotIn("context", original.features)
        self.assertIn("context", attached.features)
        for key, value in original.features.items():
            self.assertIs(attached.features[key], value)
        self.assertIs(attached.target, original.target)
        self.assertIs(attached.game_ids, original.game_ids)

    def test_attachment_rejects_identity_permutation_or_count_mismatch(self):
        original = self.split()
        for changed in (replace(original, game_ids=original.game_ids[::-1]),
                        replace(original, stint_ids=np.array(["wrong"] * 5)),
                        replace(original, target=original.target[:1])):
            with self.subTest(changed=changed):
                with self.assertRaisesRegex(ValueError, "context identities"):
                    data.attach_context(changed, self.root)

    def test_swapping_starting_scores_reverses_only_margin_features(self):
        before = data.load_context(self.root, "train")
        self.audit[["start_home_points", "start_away_points"]] = self.audit[
            ["start_away_points", "start_home_points"]].to_numpy()
        self.audit["score_margin_at_start"] *= -1
        self.save()
        after = data.load_context(self.root, "train")
        np.testing.assert_allclose(after[:, [0, 4, 5]], -before[:, [0, 4, 5]])
        np.testing.assert_array_equal(after[:, [1, 2, 3]], before[:, [1, 2, 3]])

    def test_optional_redundant_metadata_must_agree_with_starting_state(self):
        original = self.audit.copy()
        for column, value in (("elapsed_game_minutes", 1.), ("score_margin_at_start", 1.),
                              ("starting_margin", 1.)):
            self.audit = original.copy()
            if column not in self.audit:
                self.audit[column] = self.audit.start_home_points - self.audit.start_away_points
            self.audit.loc[0, column] = value
            self.save()
            with self.subTest(column=column):
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    data.load_context(self.root, "train")
        self.audit = original.drop(columns=["elapsed_game_minutes", "score_margin_at_start"])
        self.save()
        self.assertEqual(data.load_context(self.root, "train").shape, (5, 6))

    def test_invalid_metadata_is_rejected(self):
        original = self.audit.copy()
        cases = (("start_home_points", -1), ("start_home_points", .5),
                 ("start_away_points", np.nan), ("start_period", 0), ("start_period", 1.5),
                 ("start_seconds_remaining", -1), ("start_seconds_remaining", 721),
                 ("starters_on_court", -1), ("starters_on_court", 11), ("starters_on_court", .5),
                 ("elapsed_game_minutes", np.inf))
        for column, value in cases:
            self.audit = original.copy()
            self.audit[column] = self.audit[column].astype(float)
            self.audit.loc[0, column] = value
            self.save()
            with self.subTest(column=column, value=value):
                with self.assertRaises(ValueError):
                    data.load_context(self.root, "train")
        self.audit = original.copy()
        self.audit.loc[2, "start_seconds_remaining"] = 301
        self.save()
        with self.assertRaisesRegex(ValueError, "seconds remaining"):
            data.load_context(self.root, "train")

    def test_invalid_identity_and_array_order_are_rejected(self):
        original = self.audit.copy()
        for change in ("duplicate", "empty", "missing", "order", "column"):
            self.audit = original.copy()
            if change == "duplicate":
                self.audit.loc[1, ["game_id", "stint_id"]] = self.audit.loc[0, ["game_id", "stint_id"]]
            elif change == "empty":
                self.audit.loc[0, "game_id"] = " "
            elif change == "missing":
                self.audit.loc[0, "stint_id"] = None
            elif change == "order":
                self.audit["array_index"] = np.arange(5)[::-1]
            else:
                self.audit = self.audit.drop(columns=["start_period"])
            self.save()
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    data.load_context(self.root, "train")

    def test_wrapper_attaches_context_only_when_requested(self):
        original = self.split()
        with patch.object(data.source_data, "load_split", return_value=original) as loader:
            plain = data.load_split(self.root, "train", {"1": 1}, feature_count=3)
            loader.assert_called_once_with(self.root, "train", {"1": 1}, feature_count=3)
            self.assertIs(plain, original)
        with patch.object(data.source_data, "load_split", return_value=original):
            contextual = data.load_split(self.root, "train", {"1": 1}, feature_count=3, use_context=True)
            self.assertIn("context", contextual.features)
            self.assertIs(contextual.features["home_stats"], original.features["home_stats"])
        with self.assertRaisesRegex(ValueError, "use_context"):
            data.load_split(self.root, "train", {}, use_context="yes")


if __name__ == "__main__":
    unittest.main()
