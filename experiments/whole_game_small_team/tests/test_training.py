from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_player_vectors.tests.fixture import make_data
from experiments.whole_game_small_team import data,train
from experiments.whole_game_small_team.run import SPECIFICATIONS


class TrainingTests(unittest.TestCase):
    def test_matched_team_controls_train_and_freeze_without_test_outcomes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = make_data(root/"input")
            original_load,original_read = np.load,pd.read_parquet
            def guard_load(path,*args,**kwargs):
                self.assertNotEqual(Path(path).name,"test.npz")
                return original_load(path,*args,**kwargs)
            def guard_read(path,*args,**kwargs):
                if Path(path).name == "test_audit.parquet":
                    self.assertEqual(kwargs.get("columns"),source.IDENTITY_COLUMNS)
                return original_read(path,*args,**kwargs)
            hashes = []
            with patch.object(np,"load",side_effect=guard_load),patch.object(pd,"read_parquet",side_effect=guard_read):
                cache = data.load_cache(directory)
                for spec in SPECIFICATIONS:
                    output = root/spec["experiment_name"]
                    metrics = train.run(directory,output,dict(epochs=1,batch_size=2,threads=1,
                        model_config=dict(dropout=0.)) | spec,cache=cache)
                    saved = source.read(output/"config.json")
                    hashes.append(saved["initial_weight_sha256"])
                    self.assertFalse(metrics["test_evaluated"])
                    self.assertEqual(saved["model_config"]["player_embedding_dim"],8)
                    self.assertEqual(saved["model_config"]["team_embedding_dim"],4)
                    checkpoint = source.read(output/"best_checkpoint.json")
                    self.assertAlmostEqual(checkpoint["val_outcome_bce"],metrics["dev"]["metrics"]["outcome_bce"],places=5)
                    if spec["team_disabled"]:
                        diagnostic = source.read(output/"team_diagnostics.json")
                        self.assertEqual(diagnostic["masked_dev"]["mean_absolute_score_change"],0.)
            self.assertEqual(hashes[0],hashes[1])
            before = (output/"best.keras").read_bytes()
            result = train.evaluate(output,cache=data.load_cache(directory,training=False))
            self.assertEqual(result["metrics"]["examples"],3)
            self.assertEqual(before,(output/"best.keras").read_bytes())
        keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
