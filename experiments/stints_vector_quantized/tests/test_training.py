"""Warm-start fitting, training-only codebooks, and frozen evaluation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_unfiltered_bce.network import StintMLP
from experiments.stints_vector_quantized import audit, run, train
from experiments.stints_vector_quantized.model import QuantizedStintMLP


def prepared_fixture(root):
    directory = root/"input"/"seed_42"
    parent = root/"parents"/"config_02"/"seed_42"
    directory.mkdir(parents=True)
    parent.mkdir(parents=True)
    profiles = np.random.default_rng(84).normal(size=(96,507)).astype(np.float32)
    names = [f"feature_{index}" for index in range(507)]
    manifest = dict(feature_names=names,context_features=[])
    preprocessing = dict(feature_names=names,clip_percentiles=[3.,97.])
    np.save(directory/"profiles.npy",profiles,allow_pickle=False)
    base.write_json(directory/"feature_manifest.json",manifest)
    base.write_json(directory/"preprocessing.json",preprocessing)
    offset = 0
    for name,count,first,available in (("train",24,0,64),("dev",4,64,16),("test",4,80,16)):
        home = np.array([first+(5*row+np.arange(5))%available for row in range(count)],np.int64)
        away = np.array([first+(5*row+np.arange(5,10))%available for row in range(count)],np.int64)
        np.savez(directory/f"{name}.npz",home_indices=home,away_indices=away,
            row_indices=np.arange(offset,offset+count,dtype=np.int64),
            target=np.array([0.,.5,1.]*((count+2)//3),np.float32)[:count])
        offset += count
    torch.manual_seed(42)
    baseline = StintMLP(dropout=0.)
    torch.save(dict(model_config=baseline.config,state_dict=baseline.state_dict(),epoch=0,
        train_prior=.5,feature_names=names,preprocessing=preprocessing,
        input_sha256=base.provenance(directory),checkpoint_metric="dev_bce"),parent/"best.pt")
    base.write_json(root/"parents"/"selection.json",dict(selected_configuration="config_02",seeds=[42,43,44],
        checkpoint_sha256={"42":base.digest(parent/"best.pt")}))
    return directory,parent,profiles


class QuantizedTrainingTests(unittest.TestCase):
    def test_only_training_profiles_initialize_codes_and_frozen_evaluation_preserves_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory,parent,profiles = prepared_fixture(root)
            output = root/"study"/"seed_42"
            original_load = np.load
            original_init = QuantizedStintMLP.initialize_codebook
            original_refresh = QuantizedStintMLP.refresh_unused_codebook
            initialized,refreshed = [],[]
            def no_test(path,*args,**kwargs):
                self.assertNotEqual(Path(path).name,"test.npz")
                return original_load(path,*args,**kwargs)
            def initialize(model,values,*args,**kwargs):
                torch.testing.assert_close(values,torch.from_numpy(profiles[:64]),atol=0,rtol=0)
                initialized.append(values.detach().clone())
                return original_init(model,values,*args,**kwargs)
            def refresh(model,values,*args,**kwargs):
                torch.testing.assert_close(values,torch.from_numpy(profiles[:64]),atol=0,rtol=0)
                refreshed.append(values.detach().clone())
                return original_refresh(model,values,*args,**kwargs)
            parent_before = (parent/"best.pt").read_bytes()
            with patch.object(np,"load",side_effect=no_test), \
                 patch.object(QuantizedStintMLP,"initialize_codebook",autospec=True,side_effect=initialize), \
                 patch.object(QuantizedStintMLP,"refresh_unused_codebook",autospec=True,side_effect=refresh):
                metrics = train.run(directory,output,parent,
                    dict(epochs=1,batch_size=8,threads=1,patience=2))
            self.assertEqual(len(initialized),1)
            self.assertGreaterEqual(len(refreshed),3)
            self.assertFalse(metrics["test_evaluated"])
            self.assertNotIn("test",metrics)
            self.assertEqual(metrics["last_epoch"],1)
            saved = base.read_json(output/"config.json")
            self.assertEqual(saved["training_profile_count"],64)
            self.assertEqual(saved["training_profile_indices"],list(range(64)))
            self.assertEqual(saved["initialization"]["occupied_codes"],32)
            self.assertEqual((parent/"best.pt").read_bytes(),parent_before)
            with self.assertRaisesRegex(ValueError,"Complete all three VQ fits"):
                run.freeze(root/"study",root/"input",root/"parents",saved["training"])
            selected_before = (output/"best.pt").read_bytes()
            checkpoint = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
            self.assertEqual(metrics["best_epoch"],checkpoint["epoch"])
            self.assertEqual(checkpoint["model_config"]["num_prototypes"],32)
            # The descriptive count must use memberships only, including on test.
            class NoLabels:
                def __init__(self,archive):
                    self.archive = archive
                def __getattr__(self,key):
                    return getattr(self.archive,key)
                def __enter__(self):
                    return self
                def __exit__(self,*args):
                    return self.archive.__exit__(*args)
                def __getitem__(self,key):
                    if key == "target":
                        raise AssertionError("Counting prototype combinations must not load outcomes")
                    return self.archive[key]
            def no_labels(path,*args,**kwargs):
                loaded = original_load(path,*args,**kwargs)
                return NoLabels(loaded) if hasattr(loaded,"files") else loaded
            with patch.object(np,"load",side_effect=no_labels), \
                 patch.object(QuantizedStintMLP,"forward",side_effect=AssertionError("Audit executed scorer/pooling")):
                counts = audit.audit_run(directory,output)
            self.assertEqual(counts["examples"],32)
            self.assertEqual(counts["distinct_quantized_vectors"],32)
            self.assertEqual(counts["occupied_prototypes_in_train"],32)
            self.assertFalse(counts["labels_loaded"])
            self.assertFalse(counts["pooling_executed"])
            result = train.evaluate_test(directory,output)
            self.assertEqual(result["model"]["examples"],4)
            self.assertTrue(base.read_json(output/"metrics.json")["test_evaluated"])
            self.assertEqual((output/"best.pt").read_bytes(),selected_before)
            self.assertEqual((parent/"best.pt").read_bytes(),parent_before)


if __name__ == "__main__":
    unittest.main()
