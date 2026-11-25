from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data
from experiments.whole_game_player_vectors.tests.fixture import make_data
from experiments.whole_game_attention128 import train
from experiments.whole_game_attention128.run import SPECIFICATIONS
from experiments.whole_game_attention128.tests.test_attention import SMALL


class TrainingTests(unittest.TestCase):
    def test_bce_only_architectures_fit_and_freeze_without_test_outcomes(self):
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
            common = []
            with patch.object(np, "load", side_effect=guard_load), patch.object(pd, "read_parquet", side_effect=guard_read):
                cache = data.load_cache(directory)
                for spec in SPECIFICATIONS:
                    output = root/spec["experiment_name"]
                    config = dict(epochs=1, batch_size=2, threads=1, experiment_name=spec["experiment_name"],
                                  model_config=SMALL | {k:spec[k] for k in ("architecture", "player_embedding_dim")})
                    metrics = train.run(directory, output, config, cache=cache)
                    self.assertFalse(metrics["test_evaluated"])
                    saved = data.read(output/"config.json")
                    self.assertEqual(saved["loss"], "binary_crossentropy")
                    self.assertEqual(saved["auxiliary_losses"], [])
                    self.assertEqual(set(saved["model_input_names"]), train.INPUT_NAMES)
                    self.assertNotIn("minutes", saved["model_input_names"])
                    if spec["player_embedding_dim"] == 128:
                        common.append(saved["initial_components"])
                    checkpoint = data.read(output/"best_checkpoint.json")
                    self.assertAlmostEqual(checkpoint["val_outcome_bce"], metrics["dev"]["metrics"]["outcome_bce"], places=5)
            self.assertTrue(all(item == common[0] for item in common))
            frozen = (output/"best.keras").read_bytes()
            metrics = train.evaluate(output, cache=data.load_cache(directory, training=False))
            self.assertEqual(metrics["metrics"]["examples"], 3)
            self.assertEqual(frozen, (output/"best.keras").read_bytes())
        keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
