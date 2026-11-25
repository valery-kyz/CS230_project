"""The number of prototype profiles is independent of their feature width."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_vector_quantized import audit, train
from experiments.stints_vector_quantized.model import QuantizedStintMLP
from experiments.stints_vector_quantized.tests.test_training import prepared_fixture


class ProfileCountTests(unittest.TestCase):
    def test_count_is_configurable_while_default_remains_thirty_two(self):
        self.assertEqual(train.configuration()["num_prototypes"],32)
        self.assertEqual(train.configuration(dict(num_prototypes=24))["num_prototypes"],24)
        for invalid in (0,-1,True,24.0,"24",float("inf")):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                train.configuration(dict(num_prototypes=invalid))

    def test_twenty_four_profile_training_keeps_thirty_two_features_and_frozen_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory,parent,profiles = prepared_fixture(root)
            output = root/"vq24"/"seed_42"
            source_hashes = base.provenance(directory,include_test=True)
            parent_before = (parent/"best.pt").read_bytes()
            original_load = np.load
            def no_test(path,*args,**kwargs):
                self.assertNotEqual(Path(path).name,"test.npz")
                return original_load(path,*args,**kwargs)
            with patch.object(np,"load",side_effect=no_test):
                metrics = train.run(directory,output,parent,dict(num_prototypes=24,
                    epochs=1,batch_size=8,threads=1,patience=2))
            config = base.read_json(output/"config.json")
            self.assertEqual(config["profile_count"],24)
            self.assertEqual(config["profile_feature_count"],32)
            self.assertEqual(config["initialization"]["occupied_codes"],24)
            self.assertEqual(config["training_profile_indices"],list(range(64)))
            self.assertEqual(config["input_sha256"],{name:value for name,value in source_hashes.items()
                                                      if name != "test.npz"})
            self.assertTrue(config["warm_start"])
            self.assertEqual(config["parent_checkpoint_sha256"],base.digest(parent/"best.pt"))
            self.assertFalse(metrics["test_evaluated"])
            selected_before = (output/"best.pt").read_bytes()
            saved = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
            network = QuantizedStintMLP(**saved["model_config"])
            network.load_state_dict(saved["state_dict"],strict=True)
            network.eval()
            self.assertEqual(tuple(network.codebook.weight.shape),(24,32))
            self.assertEqual(network.encoder[2].out_features,32)
            self.assertEqual(network.scorer[0].in_features,128)
            with torch.inference_mode():
                assignments,vectors = network.encode_assignments(torch.from_numpy(profiles))
            self.assertEqual(tuple(vectors.shape),(96,32))
            self.assertEqual(len(torch.unique(vectors,dim=0)),24)
            self.assertEqual(len(torch.unique(assignments[:64])),24)
            counts = audit.audit_run(directory,output)
            self.assertEqual(counts["num_prototypes"],24)
            self.assertEqual(counts["distinct_quantized_vectors"],24)
            self.assertEqual(counts["occupied_prototypes_in_train"],24)
            self.assertEqual(len(counts["profile_counts_per_prototype"]),24)
            self.assertEqual(counts["examples"],32)
            self.assertFalse(counts["pooling_executed"])
            self.assertLessEqual(counts["unique_stints"],counts["original_unique_stints"])
            self.assertEqual(np.load(output/"codebook.npy",allow_pickle=False).shape,(24,32))
            self.assertEqual(np.load(output/"profile_assignments.npy",allow_pickle=False).shape,(96,))
            result = train.evaluate_test(directory,output)
            self.assertEqual(result["model"]["examples"],4)
            self.assertEqual(base.provenance(directory,include_test=True),source_hashes)
            self.assertEqual((output/"best.pt").read_bytes(),selected_before)
            self.assertEqual((parent/"best.pt").read_bytes(),parent_before)


if __name__ == "__main__":
    unittest.main()
