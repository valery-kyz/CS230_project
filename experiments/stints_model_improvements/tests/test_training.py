"""Real small-data fitting checks for cached controlled model comparisons."""
from pathlib import Path
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.stints_model_improvements import train
from experiments.stints_outcome_labels.tests import test_training as source_fixture


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = source_fixture.TrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.data = self.fixture.data.resolve()
        self.root = self.fixture.fixture.root
        self.config = dict(epochs=1, batch_size=2, patience=2, threads=1, seed=42,
            model_config=dict(feature_count=3, player_embedding_dim=2, encoder_hidden_dim=6,
                pooled_dim=4, scorer_hidden_dim=5, context_dim=6,
                embedding_l2=1e-4, additive_l2=1e-4))

    def tearDown(self):
        keras.backend.clear_session()

    def test_all_families_fit_from_one_cache_and_restore_without_held_out_fitting(self):
        original_load, original_read = np.load, pd.read_parquet
        identities = {"game_id", "stint_id", "game_date", "array_index", "split"}

        def guarded_load(path, *args, **kwargs):
            name = Path(path).name if isinstance(path, (str, Path)) else Path(getattr(path, "name", "")).name
            self.assertNotEqual(name, "test.npz", "Fitting may not read held-out tensors")
            return original_load(path, *args, **kwargs)

        def guarded_read(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                columns = kwargs.get("columns")
                self.assertIsNotNone(columns, "Fitting may read only held-out identity columns")
                self.assertLessEqual(set(columns), identities)
            return original_read(path, *args, **kwargs)

        specifications = (
            ("mlp_base", "mlp", 1e-4, False),
            ("mlp_weak", "mlp", 1e-6, False),
            ("mlp_noids", "mlp", 0., True),
            ("mlp_context", "mlp_context", 1e-4, False),
            ("context_only", "context_only", 1e-4, False),
            ("additive", "additive", 1e-4, False),
            ("additive_context", "additive_context", 1e-4, False),
        )
        expected_inputs = {
            "mlp": {"home_stats", "away_stats", "home_ids", "away_ids", "minutes"},
            "mlp_context": {"home_stats", "away_stats", "home_ids", "away_ids", "minutes", "context"},
            "context_only": {"minutes", "context"},
            "additive": {"home_ids", "away_ids", "minutes"},
            "additive_context": {"home_ids", "away_ids", "minutes", "context"},
        }
        outputs, initial_hashes = {}, {}
        with patch.object(np, "load", side_effect=guarded_load), \
             patch.object(pd, "read_parquet", side_effect=guarded_read):
            cache = train.load_cache(self.data, feature_count=3)
            saved_home_ids = cache["splits"]["train"].features["home_ids"].copy()
            saved_stats = cache["splits"]["train"].features["home_stats"]
            self.assertEqual(set(cache["splits"]), {"train", "dev"})
            for name, variant, l2, disabled in specifications:
                with self.subTest(name=name):
                    config = self.config | dict(experiment_name=name, variant=variant,
                        identity_disabled=disabled,
                        model_config=self.config["model_config"] | dict(embedding_l2=l2))
                    destination = self.root / f"improvement_{name}"
                    # Passing the cache must avoid a second data load/refit.
                    with patch.object(train, "load_cache", side_effect=AssertionError("Reloading shared training cache")):
                        result = train.run(self.data, destination, config, cache=cache)
                    outputs[name] = destination
                    record = train.base.read_json(destination / "config.json")
                    initial_hashes[name] = record["initial_weight_sha256"]
                    self.assertEqual(record["checkpoint_metric"], "val_outcome_bce")
                    self.assertFalse(record["test_used_during_training"])
                    self.assertEqual(record["identity_disabled"], disabled)
                    self.assertFalse(result["test_evaluated"])
                    self.assertNotIn("test", result)
                    self.assertEqual(result["train"]["metrics"]["examples"], 5)
                    self.assertEqual(result["dev"]["metrics"]["examples"], 3)
                    saved = train.base.read_json(destination / "best_checkpoint.json")
                    self.assertEqual(saved["epoch"], 1)
                    self.assertAlmostEqual(saved["val_outcome_bce"],
                                           result["dev"]["metrics"]["outcome_bce"], places=5)
                    self.assertEqual((destination / "initial_identity.npy").is_file(), variant != "context_only")
                    model = keras.models.load_model(destination / "best.keras")
                    prepared = train.model_split(cache["splits"]["dev"], model, disabled)
                    self.assertEqual(set(prepared.features), expected_inputs[variant])
                    if disabled:
                        self.assertTrue(np.all(prepared.features["home_ids"] == 0))
                        self.assertTrue(np.all(prepared.features["away_ids"] == 0))
                    restored = train.base.predict(model, prepared, batch_size=2)
                    with np.load(destination / "dev_predictions.npz", allow_pickle=False) as archive:
                        np.testing.assert_array_equal(restored, archive["score"])
                    if variant != "context_only":
                        diagnostics = train.base.read_json(destination / "embedding_diagnostics.json")
                        self.assertTrue(diagnostics["identity_path"])
                        self.assertEqual(diagnostics["identity_disabled"], disabled)
                        if not disabled:
                            self.assertEqual(len(diagnostics["shuffled_dev"]), 5)
                    np.testing.assert_array_equal(cache["splits"]["train"].features["home_ids"], saved_home_ids)
                    self.assertIs(cache["splits"]["train"].features["home_stats"], saved_stats)
        self.assertEqual(len({initial_hashes[name] for name in ("mlp_base", "mlp_weak", "mlp_noids")}), 1)

        # Load held-out tensors once, only after every checkpoint has frozen.
        test_cache = train.load_cache(self.data, training=False, feature_count=3)
        self.assertEqual(set(test_cache["splits"]), {"test"})
        for name, destination in outputs.items():
            with self.subTest(evaluation=name):
                frozen = {path: path.read_bytes() for path in (destination / "best.keras",
                    destination / "config.json", destination / "vocabulary.json", destination / "preprocessing.json")}
                with patch.object(train, "load_cache", side_effect=AssertionError("Reloading test cache")), \
                     patch.object(keras.Model, "fit", side_effect=AssertionError("Refitting frozen checkpoint")):
                    result = train.evaluate(destination, cache=test_cache)
                self.assertEqual(result["metrics"]["examples"], 2)
                self.assertTrue(train.base.read_json(destination / "metrics.json")["test_evaluated"])
                for path, original in frozen.items():
                    self.assertEqual(path.read_bytes(), original)

    def test_context_only_split_does_not_retain_unused_lineup_arrays(self):
        cache = train.load_cache(self.data, feature_count=3)
        model = train.build_model(len(cache["vocabulary"]) + 1, "context_only", **self.config["model_config"])
        selected = train.model_split(cache["splits"]["train"], model)
        self.assertEqual(set(selected.features), {"minutes", "context"})
        self.assertIs(selected.features["context"], cache["splits"]["train"].features["context"])
        self.assertIs(selected.features["minutes"], cache["splits"]["train"].features["minutes"])

    def test_evaluation_rejects_another_dataset_cache_before_loading_checkpoint(self):
        destination = self.root / "improvement_wrong_cache"
        destination.mkdir()
        train.base.write_json(destination / "config.json", self.config | dict(data_dir=str(self.data)))
        other_cache = dict(directory=self.data.parent / "unrelated_prepared_data")
        with patch.object(keras.models, "load_model", side_effect=AssertionError("Loading wrong-cohort checkpoint")):
            with self.assertRaisesRegex(ValueError, "another dataset"):
                train.evaluate(destination, cache=other_cache)


if __name__ == "__main__":
    unittest.main()
