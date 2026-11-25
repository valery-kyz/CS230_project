from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stints_unfiltered_bce.encoder_uniqueness import encoded_stages, count_stage, load_lineups
from experiments.stints_unfiltered_bce.network import StintMLP


class EncoderUniquenessTests(unittest.TestCase):
    def test_player_permutations_are_equal_but_home_away_orientation_is_preserved(self):
        values = np.arange(50,dtype=np.float32).reshape(10,5)
        home = np.array([[0,1,2,3,4],[4,2,0,3,1],[5,6,7,8,9],[0,1,2,3,4]],np.int64)
        away = np.array([[5,6,7,8,9],[9,6,8,5,7],[0,1,2,3,4],[5,6,7,8,9]],np.int64)
        codes = np.array([0,1,2,2],np.int8)
        result = count_stage(values,home,away,codes)
        self.assertEqual(result["unique_stints"],2)
        self.assertEqual(result["unique_player_vectors"],10)
        self.assertEqual(result["zero_player_vectors"],0)
        self.assertAlmostEqual(result["zero_activation_fraction"],1/50)
        self.assertEqual(result["per_split"]["train"]["examples"],1)
        self.assertEqual(result["per_split"]["dev"]["unique_stints"],1)
        self.assertEqual(result["per_split"]["dev"]["rows_seen_in_train"],1)
        self.assertEqual(result["per_split"]["test"]["unique_stints"],2)
        self.assertEqual(result["per_split"]["test"]["rows_seen_in_train"],1)

    def test_real_player_layers_are_extracted_before_pooling_and_relu_can_merge_stints(self):
        profiles = np.zeros((11,507),np.float32)
        profiles[:,0] = [-1,1,2,3,4,5,6,7,8,9,-2]
        model = StintMLP(dropout=0.)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.encoder[0].weight[0,0] = 1
            model.encoder[2].weight[0,0] = 1
        stages = encoded_stages(model,profiles)
        widths = dict(input_507=507,linear_64=64,relu_64=64,linear_32=32,relu_32=32)
        self.assertEqual(set(stages),set(widths))
        for name,width in widths.items():
            self.assertEqual(stages[name].shape,(11,width))
            self.assertEqual(stages[name].dtype,np.float32)
            self.assertTrue(np.isfinite(stages[name]).all())
        np.testing.assert_array_equal(stages["input_507"],profiles)
        self.assertEqual(stages["linear_64"][0,0],-1)
        self.assertEqual(stages["linear_64"][10,0],-2)
        np.testing.assert_array_equal(stages["relu_64"][[0,10]],np.zeros((2,64),np.float32))
        home = np.array([[0,1,2,3,4],[10,1,2,3,4],[4,3,2,1,0]],np.int64)
        away = np.tile(np.arange(5,10,dtype=np.int64),(3,1))
        codes = np.arange(3,dtype=np.int8)
        before = count_stage(stages["input_507"],home,away,codes)
        after_first = count_stage(stages["relu_64"],home,away,codes)
        after_second = count_stage(stages["relu_32"],home,away,codes)
        self.assertEqual(before["unique_stints"],2)
        self.assertEqual(after_first["unique_stints"],1)
        self.assertEqual(after_second["unique_stints"],1)
        self.assertEqual(after_first["unique_player_vectors"],10)
        self.assertEqual(after_first["zero_player_vectors"],2)

    def test_equal_team_means_do_not_merge_different_five_player_multisets(self):
        values = np.arange(12,dtype=np.float32)[:,None]
        home = np.array([[0,1,2,3,9],[0,1,2,4,8],[9,3,2,1,0]],np.int64)
        away = np.tile(np.array([5,6,7,10,11],np.int64),(3,1))
        self.assertEqual(float(values[home[0]].mean()),float(values[home[1]].mean()))
        result = count_stage(values,home,away,np.arange(3,dtype=np.int8))
        self.assertEqual(result["unique_stints"],2)
        self.assertEqual(result["per_split"]["dev"]["rows_seen_in_train"],0)
        self.assertEqual(result["per_split"]["test"]["rows_seen_in_train"],1)

    def test_lineup_loader_never_reads_target_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source_rows = dict(train=[2,0],dev=[3],test=[1])
            for split,rows in source_rows.items():
                count = len(rows)
                np.savez(directory/f"{split}.npz",
                    home_indices=np.tile(np.arange(5,dtype=np.int64),(count,1)),
                    away_indices=np.tile(np.arange(5,10,dtype=np.int64),(count,1)),
                    row_indices=np.array(rows,np.int64),target=np.full(count,np.nan,np.float32))
            original_load = np.load
            read_keys = []
            class LabelGuard:
                def __init__(self,archive):
                    self.archive = archive
                def __getattr__(self,key):
                    return getattr(self.archive,key)
                def __enter__(self):
                    return self
                def __exit__(self,*args):
                    return self.archive.__exit__(*args)
                def __getitem__(self,key):
                    read_keys.append(key)
                    if key == "target":
                        raise AssertionError("Representation audit must not read outcome labels")
                    return self.archive[key]
            def guard(path,*args,**kwargs):
                return LabelGuard(original_load(path,*args,**kwargs))
            with patch.object(np,"load",side_effect=guard):
                result = load_lineups(directory,10)
            self.assertEqual(set(result),{"home_indices","away_indices","row_indices","split_codes"})
            self.assertNotIn("target",read_keys)
            self.assertEqual(set(read_keys),{"home_indices","away_indices","row_indices"})
            np.testing.assert_array_equal(np.sort(result["row_indices"]),np.arange(4))
            self.assertEqual(dict(zip(result["row_indices"].tolist(),result["split_codes"].tolist())),
                             {2:0,0:0,3:1,1:2})
            self.assertEqual(result["home_indices"].shape,(4,5))


if __name__ == "__main__":
    unittest.main()
