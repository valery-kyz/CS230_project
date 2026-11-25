from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.stints_vector_quantized.audit import summarize_assignments, audit_profiles
from experiments.stints_unfiltered_bce.encoder_uniqueness import load_lineups


class PrototypeCombinationTests(unittest.TestCase):
    def test_distinct_players_share_prototypes_but_multiplicity_and_orientation_survive(self):
        # Two distinct ten-player matchups have identical prototype multisets.
        assignments = np.array([0,1,1,2,3, 4,5,6,7,7]*2, np.int64)
        home = np.array([[0,1,2,3,4],[14,12,10,13,11],[5,6,7,8,9],[0,1,3,4,14]], np.int64)
        away = np.array([[5,6,7,8,9],[19,17,15,18,16],[0,1,2,3,4],[5,6,7,8,9]], np.int64)
        result = summarize_assignments(assignments,home,away,np.array([0,1,2,2],np.int8))
        self.assertEqual(result["unique_stints"],3)
        self.assertEqual(result["per_split"]["dev"]["rows_seen_in_train"],1)
        self.assertEqual(result["per_split"]["test"]["rows_seen_in_train"],0)
        self.assertEqual(result["occupied_prototypes"],8)
        self.assertEqual(sum(result["profile_counts_per_prototype"]),20)
        self.assertEqual(sum(result["player_slot_counts_per_prototype"]),40)
        self.assertGreater(result["distinct_profile_id_stint_combinations"],result["unique_stints"])

    def test_invalid_codes_indices_and_split_membership_are_rejected(self):
        assignments = np.arange(10,dtype=np.int64)
        home,away = np.arange(5)[None],np.arange(5,10)[None]
        for invalid in (assignments.astype(float),np.full(10,32),np.full(10,-1)):
            with self.assertRaises(ValueError):
                summarize_assignments(invalid,home,away,np.array([0]))
        with self.assertRaises(ValueError):
            summarize_assignments(assignments,home,away+1,np.array([0]))
        with self.assertRaises(ValueError):
            summarize_assignments(assignments,home,away,np.array([3]))

    def test_actual_equal_codebook_vectors_are_merged_and_pooling_is_never_called(self):
        class FrozenEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(()))
                self.config = dict(num_prototypes=32)
            def encode_assignments(self,profiles):
                ids = torch.arange(len(profiles),device=profiles.device,dtype=torch.long)
                # Separate IDs can still contain exactly equal learned vectors.
                return ids,torch.zeros((len(profiles),32),device=profiles.device)
            def forward(self,*args):
                raise AssertionError("Audit must not run the scoring or pooling model")
        profiles = np.zeros((10,507),np.float32)
        profiles[:,0] = np.arange(10)
        arrays = dict(home_indices=np.array([[0,1,2,3,4],[5,6,7,8,9]],np.int64),
                      away_indices=np.array([[5,6,7,8,9],[0,1,2,3,4]],np.int64),
                      split_codes=np.array([0,2],np.int8))
        model = FrozenEncoder()
        model.train()
        result = audit_profiles(model,profiles,arrays)
        self.assertTrue(model.training)
        self.assertEqual(result["original_unique_stints"],2)
        self.assertEqual(result["distinct_code_stint_combinations"],2)
        self.assertEqual(result["distinct_quantized_vectors"],1)
        self.assertEqual(result["distinct_stint_combinations"],1)
        self.assertEqual(result["distinct_inputs_merged"],1)
        self.assertFalse(result["pooling_executed"])
        self.assertFalse(result["labels_loaded"])

    def test_lineup_loader_counts_memberships_without_reading_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for code,name in enumerate(("train","dev","test")):
                np.savez(directory/f"{name}.npz",home_indices=np.arange(5,dtype=np.int64)[None],
                    away_indices=np.arange(5,10,dtype=np.int64)[None],row_indices=np.array([code],np.int64),
                    target=np.array([np.nan],np.float32))
            original = np.load
            class Guard:
                def __init__(self,archive):
                    self.archive = archive
                def __enter__(self):
                    return self
                def __exit__(self,*args):
                    return self.archive.__exit__(*args)
                @property
                def files(self):
                    return self.archive.files
                def __getitem__(self,key):
                    if key == "target":
                        raise AssertionError("Target arrays must not be read")
                    return self.archive[key]
            with patch.object(np,"load",side_effect=lambda *args,**kwargs:Guard(original(*args,**kwargs))):
                arrays = load_lineups(directory,10)
            self.assertEqual(len(arrays["row_indices"]),3)


if __name__ == "__main__":
    unittest.main()
