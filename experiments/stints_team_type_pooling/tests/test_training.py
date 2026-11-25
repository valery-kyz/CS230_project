"""Train-only team mappings and frozen-profile integration for all three modes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_vector_quantized import train as vq_train
from experiments.stints_vector_quantized.tests.test_training import prepared_fixture
from experiments.stints_vq_pooling.train import state_hash
from experiments.stints_team_type_pooling import data,run as matrix,train


class TeamPoolingTrainingTests(unittest.TestCase):
    def test_three_modes_share_initialization_and_preserve_types_during_training_and_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory,original_parent,_ = prepared_fixture(root)
            identity = directory.parent/"stints_audit.parquet"
            audit = pd.DataFrame(dict(row_index=np.arange(32,dtype=np.int64),
                home_team_id=np.where(np.arange(32)%2==0,100,200),
                away_team_id=np.where(np.arange(32)%2==0,200,100),
                home_points=np.full(32,np.nan),away_points=np.full(32,np.nan),target=np.full(32,np.nan)))
            audit.to_parquet(identity,index=False)
            source_hashes = {name:base.digest(directory/name) for name in (
                "profiles.npy","train.npz","dev.npz","test.npz")}
            identity_before = base.digest(identity)
            vq_parent = root/"vq32"/"seed_42"
            original_load,original_read = np.load,pd.read_parquet
            def no_test(path,*args,**kwargs):
                self.assertNotEqual(Path(path).name,"test.npz")
                return original_load(path,*args,**kwargs)
            def identities_only(path,*args,**kwargs):
                if Path(path).name == "stints_audit.parquet":
                    self.assertEqual(kwargs.get("columns"),data.IDENTITY_COLUMNS)
                return original_read(path,*args,**kwargs)
            hashes,initial_bce = [],[]
            with patch.object(np,"load",side_effect=no_test),patch.object(pd,"read_parquet",side_effect=identities_only):
                vq_train.run(directory,vq_parent,original_parent,
                    dict(epochs=1,batch_size=8,threads=1,patience=2))
                parent_bytes = (vq_parent/"best.pt").read_bytes()
                parent = torch.load(vq_parent/"best.pt",weights_only=True,map_location="cpu")
                frozen = {name:value.clone() for name,value in parent["state_dict"].items()
                          if name.startswith(("encoder.","codebook."))}
                for mode in ("mean","composition","team_composition"):
                    output = root/"study"/mode/"seed_42"
                    metrics = train.run(directory,output,vq_parent,
                        dict(epochs=1,batch_size=8,threads=1,patience=2,pooling=mode))
                    self.assertFalse(metrics["test_evaluated"])
                    self.assertNotIn("test",metrics)
                    self.assertEqual(metrics["last_epoch"],1)
                    config = base.read_json(output/"config.json")
                    self.assertEqual(config["team_count"],2)
                    self.assertEqual(base.read_json(output/"team_vocabulary.json"),{"100":1,"200":2})
                    self.assertEqual(config["training"]["pool_l2"],0.)
                    self.assertEqual(config["frozen_representation_sha256"],state_hash(parent["state_dict"],representation_only=True))
                    hashes.append(config["initial_weight_sha256"])
                    history = pd.read_csv(output/"history.csv")
                    initial_bce.append(history.iloc[0].dev_bce)
                    if mode in ("composition","team_composition"):
                        self.assertGreater(float(history.iloc[-1].type_interaction_norm),0.)
                    if mode == "team_composition":
                        self.assertGreater(float(history.iloc[-1].team_bias_norm),0.)
                    checkpoint = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
                    self.assertEqual(checkpoint["epoch"],metrics["best_epoch"])
                    self.assertEqual(checkpoint["model_config"]["num_teams"],3)
                    self.assertEqual(checkpoint["team_vocabulary"],{"100":1,"200":2})
                    for name,value in frozen.items():
                        torch.testing.assert_close(checkpoint["state_dict"][name],value,atol=0,rtol=0)
                    diagnostic = base.read_json(output/"attention_diagnostics.json")
                    self.assertEqual(diagnostic["scope"],"dev only")
                    self.assertEqual(diagnostic["examples"],4)
                    self.assertEqual(diagnostic["lineups"],8)
                    self.assertEqual(diagnostic["pooling"],mode)
            self.assertEqual(len(set(hashes)),1)
            np.testing.assert_array_equal(initial_bce,np.full(3,initial_bce[0]))
            with self.assertRaisesRegex(ValueError,"Complete all nine team-pooling fits"):
                matrix.freeze(root/"study",root/"input",root/"vq32",train.configuration(dict(epochs=1)))
            self.assertEqual((vq_parent/"best.pt").read_bytes(),parent_bytes)
            selected_bytes = (output/"best.pt").read_bytes()
            result = train.evaluate_test(directory,output)
            self.assertEqual(result["model"]["examples"],4)
            self.assertTrue(base.read_json(output/"metrics.json")["test_evaluated"])
            self.assertEqual((output/"best.pt").read_bytes(),selected_bytes)
            self.assertEqual((vq_parent/"best.pt").read_bytes(),parent_bytes)
            # A same-size reinterpretation of team IDs must not silently reuse the model.
            cache = data.load_cache(directory,training=False)
            wrong = cache | dict(team_vocabulary={"100":2,"200":1})
            with patch.object(data,"load_cache",return_value=wrong),self.assertRaisesRegex(ValueError,"identities changed"):
                train.evaluate_test(directory,output)
            self.assertEqual((output/"best.pt").read_bytes(),selected_bytes)
            for name,expected in source_hashes.items():
                self.assertEqual(base.digest(directory/name),expected)
            self.assertEqual(base.digest(identity),identity_before)


if __name__ == "__main__":
    unittest.main()
