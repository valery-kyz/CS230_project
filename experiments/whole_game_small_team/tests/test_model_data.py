from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_player_vectors.tests.fixture import make_data
from experiments.stints_outcome_labels.train import configure_runtime
from experiments.stints_outcome_labels.targets import per_example_bce
from experiments.whole_game_small_team import data,model,train


class ModelDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = make_data(self.root/"inputs")

    def tearDown(self):
        keras.backend.clear_session()

    def test_player_and_team_vocabs_are_train_only_and_no_test_outcomes_are_read(self):
        audit = pd.read_parquet(self.directory/"dev_audit.parquet")
        audit.loc[0,"away_team_id"] = 300
        audit.to_parquet(self.directory/"dev_audit.parquet",index=False)
        slots = pd.read_parquet(self.directory/"player_minutes_audit.parquet")
        slots.loc[slots["split"].eq("dev") & slots.array_index.eq(0) & slots.side.eq("away"),"team_id"] = 300
        slots.to_parquet(self.directory/"player_minutes_audit.parquet",index=False)
        config = source.read(self.directory/"config.json")
        config["output_sha256"]["dev_audit.parquet"] = source.file_hash(self.directory/"dev_audit.parquet")
        train.base.write_json(self.directory/"config.json",config)
        original_load,original_read = np.load,pd.read_parquet
        def guard_load(path,*args,**kwargs):
            self.assertNotEqual(Path(path).name,"test.npz")
            return original_load(path,*args,**kwargs)
        def guard_read(path,*args,**kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertEqual(kwargs.get("columns"),source.IDENTITY_COLUMNS)
            return original_read(path,*args,**kwargs)
        with patch.object(np,"load",side_effect=guard_load),patch.object(pd,"read_parquet",side_effect=guard_read):
            cache = data.load_cache(self.directory)
        self.assertEqual(cache["team_vocabulary"],{"100":1,"200":2})
        self.assertNotIn("13",cache["vocabulary"])
        self.assertEqual(cache["splits"]["dev"].features["away_team_id"][0,0],0)
        self.assertEqual(cache["splits"]["train"].features["home_team_id"].shape,(6,1))

    def test_player_and_team_embeddings_receive_task_gradients(self):
        configure_runtime(42,1)
        cache = data.load_cache(self.directory)
        network = model.build_model(13,3,7,dropout=0.,kernel_l2=0.,embedding_l2=0.)
        split = cache["splits"]["train"]
        features = {key:split.features[key][:2] for key in train.INPUT_NAMES}
        labels = (split.target[:2,0] > split.target[:2,1]).astype(np.float32)[:,None]
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(per_example_bce(labels,network(features)))
        variables = [network.get_layer(name).embeddings for name in ("player_embeddings","team_embeddings")]
        gradients = tape.gradient(loss,variables)
        for gradient in gradients:
            self.assertGreater(np.linalg.norm(tf.convert_to_tensor(gradient)),0.)
        self.assertEqual(variables[0].shape,(13,8))
        self.assertEqual(variables[1].shape,(3,4))
        self.assertEqual(network.get_layer("player_encoder").layers[0].kernel.shape[0],516)

    def test_minutes_padding_team_identity_and_saved_predictions(self):
        configure_runtime(42,1)
        cache = data.load_cache(self.directory)
        network = model.build_model(13,3,7,dropout=0.)
        features = {key:value[:2].copy() for key,value in cache["splits"]["train"].features.items() if key in train.INPUT_NAMES}
        before = network(features,training=False).numpy()
        order = [6,0,2,4,1,5,3]
        shuffled = {key:(value if key.endswith("team_id") else value[:,order]) for key,value in features.items()}
        np.testing.assert_allclose(network(shuffled,training=False),before,atol=1e-6)
        changed = {key:value.copy() for key,value in features.items()}
        for side in ("home","away"):
            changed[f"{side}_weights"] *= 60
            changed[f"{side}_stats"][:,-1] = np.nan
        np.testing.assert_allclose(network(changed,training=False),before,atol=1e-6)
        team_swapped = features | dict(home_team_id=features["away_team_id"],away_team_id=features["home_team_id"])
        self.assertGreater(float(np.max(np.abs(network(team_swapped)-before))),1e-7)
        path = self.root/"best.keras"
        network.save(path)
        np.testing.assert_allclose(keras.models.load_model(path)(features,training=False),before,atol=1e-6)
        masked = train.with_teams(cache["splits"]["dev"],True)
        self.assertTrue(np.all(masked.features["home_team_id"] == 0))
        np.testing.assert_array_equal(masked.features["home_weights"],cache["splits"]["dev"].features["home_weights"])


if __name__ == "__main__":
    unittest.main()
