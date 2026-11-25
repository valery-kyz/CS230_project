"""The tiny-fit diagnostic must avoid impossible effective-input conflicts."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import keras
import numpy as np

from experiments.stints_attention_regression.data import StintSplit
from experiments.stints_attention_regression.memorization import load_train_prefix, run, select_subset
from experiments.stints_attention_regression.tests.test_training import write_dataset


def synthetic_split(count=6):
    rng = np.random.default_rng(12)
    return StintSplit(
        features={side: rng.normal(size=(count, 5, 3)).astype(np.float32) for side in ("home", "away")},
        target=np.resize(np.array([-2, 0, 3], np.float32), count).reshape(-1, 1),
        metadata={
            "duration_seconds": np.full(count, 60, np.float32),
            "start_period": np.ones(count, np.float32),
            "start_seconds_remaining": np.full(count, 600, np.float32),
            "start_score_margin": np.zeros(count, np.float32),
            "starters_on_court": np.full(count, 10, np.float32),
        },
        game_ids=np.array([f"game{i}" for i in range(count)]),
        dates=np.full(count, np.datetime64("2021-01-01")),
        stint_ids=np.array([f"stint{i}" for i in range(count)]), split="train",
    )


class SubsetSelectionTests(unittest.TestCase):
    def test_selection_is_reproducible_and_covers_all_margin_signs(self):
        split = synthetic_split()
        first = select_subset(split, count=6, seed=42)
        second = select_subset(split, count=6, seed=42)
        np.testing.assert_array_equal(first.indices, second.indices)
        self.assertEqual(set(np.sign(first.data.target.reshape(-1))), {-1, 0, 1})
        self.assertEqual(len(first.data), 6)
        self.assertEqual(first.fingerprints, second.fingerprints)

    def test_permutations_and_swapped_teams_do_not_create_new_effective_inputs(self):
        split = synthetic_split()
        home = np.concatenate([split.features["home"], split.features["home"][[0], ::-1],
                               split.features["away"][[1]], split.features["home"][[2]]])
        away = np.concatenate([split.features["away"], split.features["away"][[0], ::-1],
                               split.features["home"][[1]], split.features["home"][[2]]])
        expanded = replace(
            split, features={"home": home, "away": away},
            target=np.concatenate([split.target, [[99], [-99], [7]]]).astype(np.float32),
            metadata={key: np.concatenate([value, value[:3]]) for key, value in split.metadata.items()},
            game_ids=np.array([f"game{i}" for i in range(9)]),
            dates=np.full(9, np.datetime64("2021-01-01")),
            stint_ids=np.array([f"stint{i}" for i in range(9)]),
        )
        result = select_subset(expanded, count=6, seed=42)
        self.assertEqual(result.skipped_identical_inputs, 1)
        self.assertEqual(result.skipped_repeated_or_swapped_inputs, 2)
        unordered = [tuple(sorted(pair)) for pair in result.fingerprints]
        self.assertEqual(len(set(unordered)), 6)
        self.assertTrue(all(first != second for first, second in result.fingerprints))

    def test_different_source_ids_do_not_hide_duplicate_features(self):
        split = synthetic_split(count=2)
        repeated = replace(split, features={key: np.repeat(value[:1], 2, axis=0)
                                             for key, value in split.features.items()})
        with self.assertRaisesRegex(ValueError, "eligible unique"):
            select_subset(repeated, count=2)

    def test_selection_requires_training_rows_and_margin_variety(self):
        split = synthetic_split()
        with self.assertRaisesRegex(ValueError, "training partition"):
            select_subset(replace(split, split="dev"), count=3)
        with self.assertRaisesRegex(ValueError, "negative, zero and positive"):
            select_subset(replace(split, target=np.ones((6, 1), np.float32)), count=3)


class TinyFitTests(unittest.TestCase):
    def test_bounded_training_only_fit_saves_reproducible_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, output = root / "data", root / "memorization"
            directory.mkdir()
            write_dataset(directory)
            # The diagnostic must work even when held-out tensors and audits
            # are unavailable. Its data access is restricted to train files.
            for split in ("dev", "test"):
                (directory / f"{split}.npz").unlink()
                (directory / f"{split}_audit.parquet").unlink()
            prefix = load_train_prefix(directory, candidate_rows=3)
            self.assertEqual(len(prefix), 3)
            np.testing.assert_array_equal(prefix.target.reshape(-1), [0, 3, -2])
            result = run(
                directory, output, examples=4, max_steps=64, candidate_rows=4,
                learning_rate=0.001, log_every=16, threads=1, verbose=False,
                mse_threshold=1e-9, max_error_threshold=1e-5,
                model_config=dict(feature_count=3, encoder_hidden_dim=8, embedding_dim=4,
                                  attention_heads=2, ffn_hidden_dim=8, dropout=0.9),
            )
            self.assertLess(result["best_mse"], result["initial_mse"])
            self.assertLessEqual(result["steps_completed"], 64)
            self.assertFalse(result["dev_or_test_read"])
            self.assertEqual(sum(result["target_counts"].values()), 4)
            self.assertEqual(
                result["passed"], result["best_mse"] <= 1e-9 and result["max_absolute_error"] <= 1e-5,
            )
            record = json.loads((output / "config.json").read_text())
            self.assertEqual(record["model_config"]["dropout"], 0.0)
            self.assertEqual(record["source_partition"], "train")
            self.assertEqual(record["loss"], "unweighted full-batch MSE")
            self.assertEqual(set(record["source_sha256"]), {
                "train.npz", "train_audit.parquet", "summary.json", "feature_manifest.json", "preprocessing.json",
            })
            for name in ("best.keras", "history.csv", "selection.csv", "predictions.csv", "metrics.json"):
                self.assertTrue((output / name).is_file(), name)
            with (output / "predictions.csv").open(newline="") as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), 4)
            selection = select_subset(load_train_prefix(directory, 4), count=4, seed=42)
            restored = keras.models.load_model(output / "best.keras", compile=False)
            prediction = np.asarray(restored(selection.data.features, training=False)).reshape(-1)
            np.testing.assert_allclose(prediction, [float(row["prediction"]) for row in saved], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
