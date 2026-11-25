from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import train, data
from experiments.whole_game_player_vectors.run import SPECIFICATIONS
from experiments.whole_game_player_vectors.tests.fixture import make_data


class TrainingTests(unittest.TestCase):
    def test_all_controls_fit_and_restore_without_opening_test_outcomes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = make_data(root/"inputs")
            original_load, original_read = np.load, pd.read_parquet
            def guard_load(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "test.npz")
                return original_load(path, *args, **kwargs)
            def guard_read(path, *args, **kwargs):
                if Path(path).name == "test_audit.parquet":
                    self.assertEqual(kwargs.get("columns"), data.IDENTITY_COLUMNS)
                return original_read(path, *args, **kwargs)
            hashes, all_hashes = set(), set()
            with patch.object(np, "load", side_effect=guard_load), patch.object(pd, "read_parquet", side_effect=guard_read):
                cache = data.load_cache(directory)
                for spec in SPECIFICATIONS:
                    output = root/spec["experiment_name"]
                    config = dict(epochs=1, batch_size=2, threads=1,
                        model_config=dict(encoder_hidden_dim=6, pooled_dim=4, scorer_hidden_dim=5, dropout=0.)) | spec
                    result = train.run(directory, output, config, cache=cache)
                    self.assertFalse(result["test_evaluated"])
                    saved = data.read(output/"config.json")
                    hashes.add(saved["initial_weight_sha256"])
                    all_hashes.add(saved["initial_multitask_sha256"])
                    checkpoint = data.read(output/"best_checkpoint.json")
                    self.assertAlmostEqual(checkpoint["val_outcome_bce"], result["dev"]["metrics"]["outcome_bce"], places=5)
                    self.assertEqual(result["dev"]["metrics"]["tied_examples"], 0)
            self.assertEqual(len(hashes), 1)
            self.assertEqual(len(all_hashes), 1)
            before = (output/"best_multitask.keras").read_bytes()
            test_cache = data.load_cache(directory, training=False)
            result = train.evaluate(output, cache=test_cache)
            self.assertEqual(result["metrics"]["examples"], 3)
            self.assertEqual(before, (output/"best_multitask.keras").read_bytes())
        keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
