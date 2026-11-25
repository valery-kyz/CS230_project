"""Matched pooling fits preserve the frozen player encoder and type dictionary."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_unfiltered_bce.encoder_uniqueness import load_lineups
from experiments.stints_vector_quantized import audit, train as vq_train
from experiments.stints_vector_quantized.tests import test_training as vq_fixture
from experiments.stints_vq_pooling import run, train
from experiments.stints_vq_pooling.model import PooledQuantizedStintMLP


class PoolingTrainingTests(unittest.TestCase):
    def test_matched_fits_leave_types_fixed_and_never_read_test_during_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory,original_parent,profiles = vq_fixture.prepared_fixture(root)
            parent = root/"vq32"/"seed_42"
            original_load = np.load
            def no_test(path,*args,**kwargs):
                self.assertNotEqual(Path(path).name,"test.npz")
                return original_load(path,*args,**kwargs)
            with patch.object(np,"load",side_effect=no_test):
                parent_metrics = vq_train.run(directory,parent,original_parent,
                    dict(epochs=1,batch_size=8,threads=1,patience=2))
            parent_bytes = (parent/"best.pt").read_bytes()
            parent_checkpoint = torch.load(parent/"best.pt",weights_only=True,map_location="cpu")
            frozen_hash = train.state_hash(parent_checkpoint["state_dict"],representation_only=True)
            metadata,selected_models = {},{}
            for mode in ("mean","contextual"):
                output = root/"pooling"/mode/"seed_42"
                with patch.object(np,"load",side_effect=no_test):
                    measured = train.run(directory,output,parent,dict(pooling=mode,
                        epochs=1,batch_size=8,threads=1,patience=2))
                self.assertFalse(measured["test_evaluated"])
                self.assertNotIn("test",measured)
                self.assertEqual(measured["last_epoch"],1)
                record = base.read_json(output/"config.json")
                metadata[mode] = record
                self.assertEqual(record["profile_count"],32)
                self.assertEqual(record["profile_width"],32)
                self.assertTrue(record["frozen_player_profiles"])
                self.assertFalse(record["uses_player_ids"])
                self.assertEqual(record["input_sha256"],base.provenance(directory))
                self.assertEqual(record["frozen_representation_sha256"],frozen_hash)
                with (output/"history.csv").open() as stream:
                    first = next(csv.DictReader(stream))
                self.assertEqual(first["epoch"],"0")
                for partition in ("train","dev"):
                    self.assertAlmostEqual(float(first[f"{partition}_bce"]),
                        parent_metrics[partition]["model"]["bce"],places=7)
                checkpoint = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
                self.assertEqual(checkpoint["epoch"],measured["best_epoch"])
                self.assertEqual(checkpoint["model_config"]["pooling"],mode)
                self.assertEqual(train.state_hash(checkpoint["state_dict"],representation_only=True),frozen_hash)
                for name,value in parent_checkpoint["state_dict"].items():
                    if name.startswith(("encoder.","codebook.")):
                        torch.testing.assert_close(checkpoint["state_dict"][name],value,atol=0,rtol=0)
                selected = PooledQuantizedStintMLP(**checkpoint["model_config"]).eval()
                selected.load_state_dict(checkpoint["state_dict"],strict=True)
                selected_models[mode] = selected
                self.assertTrue(all(not p.requires_grad for p in selected.encoder.parameters()))
                self.assertTrue(all(not p.requires_grad for p in selected.codebook.parameters()))
                diagnostic = base.read_json(output/"attention_diagnostics.json")
                self.assertEqual(diagnostic["scope"],"dev only; no outcome labels")
                self.assertEqual(diagnostic["examples"],4)
                self.assertEqual(sum(diagnostic["per_type_player_slots"]),40)
                if mode == "mean":
                    self.assertAlmostEqual(diagnostic["mean_absolute_uniform_deviation"],0.,places=7)
                before = (output/"best.pt").read_bytes()
                # A representation audit cannot invoke the pooling/scorer path.
                with patch.object(PooledQuantizedStintMLP,"forward",
                                  side_effect=AssertionError("Audit must not execute pooling")), \
                     patch.object(PooledQuantizedStintMLP,"pool_quantized",
                                  side_effect=AssertionError("Audit must not execute pooling")):
                    arrays = load_lineups(directory,len(profiles))
                    count = audit.audit_profiles(selected,profiles,arrays)
                self.assertFalse(count["labels_loaded"])
                self.assertFalse(count["pooling_executed"])
                self.assertEqual(count["distinct_quantized_vectors"],32)
                self.assertEqual(count["occupied_prototypes_in_train"],32)
                result = train.evaluate_test(directory,output)
                self.assertEqual(result["model"]["examples"],4)
                self.assertTrue(base.read_json(output/"metrics.json")["test_evaluated"])
                self.assertEqual((output/"best.pt").read_bytes(),before)
                self.assertEqual((parent/"best.pt").read_bytes(),parent_bytes)
            self.assertEqual(metadata["mean"]["initial_weight_sha256"],
                             metadata["contextual"]["initial_weight_sha256"])
            self.assertEqual(metadata["mean"]["frozen_representation_sha256"],
                             metadata["contextual"]["frozen_representation_sha256"])
            with torch.inference_mode():
                mean_ids,mean_vectors = selected_models["mean"].encode_assignments(torch.from_numpy(profiles))
                context_ids,context_vectors = selected_models["contextual"].encode_assignments(torch.from_numpy(profiles))
            torch.testing.assert_close(mean_ids,context_ids,atol=0,rtol=0)
            torch.testing.assert_close(mean_vectors,context_vectors,atol=0,rtol=0)
            # The tiny test deliberately contains only two of the six declared fits.
            # Freezing must stop before any source-lock/test-evaluation work.
            with self.assertRaisesRegex(ValueError,"Complete all six pooling fits"):
                run.freeze(root/"pooling",root/"input",root/"vq32",train.configuration(dict(epochs=1)))


if __name__ == "__main__":
    unittest.main()
