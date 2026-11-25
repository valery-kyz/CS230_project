"""Ensure pure-ID fitting cannot access fixed feature tensors or test outcomes."""
from pathlib import Path
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.stints_outcome_labels.tests import test_training as fixtures
from experiments.stints_embedding_only import train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.directory = self.fixture.data
        self.config = dict(epochs=1, batch_size=2, patience=2, threads=1,
            model_config=dict(player_embedding_dim=2, encoder_hidden_dim=6, pooled_dim=4,
                              scorer_hidden_dim=5, embedding_l2=1e-6))

    def tearDown(self):
        keras.backend.clear_session()

    def test_id_models_train_restore_and_evaluate_without_fixed_arrays(self):
        original_load, original_read = np.load, pd.read_parquet

        def forbid_feature_archives(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                self.assertNotIn(Path(path).name, {"train.npz", "dev.npz", "test.npz"})
            return original_load(path, *args, **kwargs)

        def forbid_test_scores(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertIsNotNone(kwargs.get("columns"))
                self.assertLessEqual(set(kwargs["columns"]),
                    {"game_id", "stint_id", "game_date", "array_index", "split"})
            return original_read(path, *args, **kwargs)

        hashes = {}
        with patch.object(np, "load", side_effect=forbid_feature_archives):
            with patch.object(pd, "read_parquet", side_effect=forbid_test_scores):
                cache = train.load_cache(self.directory)
                for context in (False, True):
                    for penalty in (1e-6, 0.):
                        variant = "embedding_context" if context else "embedding_only"
                        destination = self.fixture.fixture.root / f"id_{context}_{penalty}"
                        config = self.config | dict(variant=variant,
                            model_config=self.config["model_config"] | dict(embedding_l2=penalty))
                        result = train.run(self.directory, destination, config, cache=cache)
                        record = train.base.read_json(destination / "config.json")
                        self.assertFalse(record["uses_fixed_player_statistics"])
                        self.assertFalse(result["test_evaluated"])
                        self.assertFalse({"home_stats", "away_stats"} & set(record["model_input_names"]))
                        hashes.setdefault(context, set()).add(record["initial_weight_sha256"])
                        self.assertEqual(record["checkpoint_metric"], "val_outcome_bce")
                        checkpoint = train.base.read_json(destination / "best_checkpoint.json")
                        self.assertAlmostEqual(checkpoint["val_outcome_bce"], result["dev"]["metrics"]["outcome_bce"], places=5)
            self.assertTrue(all(len(values) == 1 for values in hashes.values()))
            test_cache = train.load_cache(self.directory, training=False)
            before = (destination / "best.keras").read_bytes()
            evaluated = train.evaluate(destination, cache=test_cache)
            self.assertEqual(evaluated["metrics"]["examples"], 2)
            self.assertEqual(before, (destination / "best.keras").read_bytes())


if __name__ == "__main__":
    unittest.main()
