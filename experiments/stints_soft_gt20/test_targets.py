import math
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from .targets import soft_targets
from .prepare import filter_partition,training_preprocessing
from .train import bce
from . import train
from experiments.stints_curated_features import train as curated


class SoftTargetTests(unittest.TestCase):
    def test_agreed_formula_and_minute_units(self):
        h=np.array([10,11,0,8,20]);a=np.array([11,10,0,8,10]);seconds=np.array([60,60,21,120,240])
        expected=[1/(1+math.exp(-(x-y)/math.sqrt(1+x+y+s/60))) for x,y,s in zip(h,a,seconds)]
        np.testing.assert_allclose(soft_targets(h,a,seconds),expected,atol=3e-8)
        np.testing.assert_allclose(soft_targets(h,a,seconds)+soft_targets(a,h,seconds),1.,atol=1e-7)

    def test_more_points_or_time_softens_same_margin(self):
        values=soft_targets([2,12,2],[1,11,1],[60,60,240])
        self.assertGreater(values[0],values[1]);self.assertGreater(values[0],values[2])

    def test_rejects_invalid_values(self):
        for h,a,t in (([1],[-1],[60]),([1.5],[0],[60]),([1],[0],[0]),([1],[0],[np.nan])):
            with self.assertRaises(ValueError):soft_targets(h,a,t)

    def test_strict_duration_boundary_and_order(self):
        part=dict(row_indices=np.array([3,1,2,0]),target=np.array([1.,0.,.5,1.]))
        filtered,positions=filter_partition(part,np.array([19.999,20.,20.001,30.]))
        np.testing.assert_array_equal(filtered["row_indices"],[3,2]);np.testing.assert_array_equal(positions,[0,2])

    def test_continuous_bce_retains_fractional_targets(self):
        self.assertAlmostEqual(bce([0.,0.,0.],[0.,.38,1.]),math.log(2))
        self.assertLess(bce([1.],[.8]),bce([-1.],[.8]))

    def test_scaler_ignores_heldout_profiles(self):
        raw=np.array([[1.],[3.],[999.]])
        parts={"train":dict(home_indices=np.array([[0]*5]),away_indices=np.array([[1]*5]))}
        parent=dict(feature_names=["a"],binary_features=[])
        _,state=training_preprocessing(raw,parts,parent)
        raw[2]=-1e9
        _,state2=training_preprocessing(raw,parts,parent)
        self.assertEqual(state,state2)

    def test_neural_loss_receives_soft_labels_but_selection_keeps_outcomes(self):
        hard=np.array([1.,.5,0.],np.float32)
        soft=np.array([.7,.5,.3],np.float32)
        cache=dict(spec=dict(feature_count=2),directory=Path("/unused"),label_kind="soft",
            profiles=torch.zeros((2,2)),manifest={},preprocessing={},
            partitions={name:dict(target=hard.copy()) for name in ("train","dev")},
            tensors={name:dict(target=torch.from_numpy(hard.copy())) for name in ("train","dev")},
            training_targets=dict(train=soft))
        class Captured(Exception):pass
        def inspect(*args,**kwargs):
            data=kwargs["dataset"]
            np.testing.assert_array_equal(data[3]["target"],hard)
            np.testing.assert_array_equal(data[4]["target"],hard)
            np.testing.assert_array_equal(data[5]["target"].numpy(),soft)
            np.testing.assert_array_equal(data[6]["target"].numpy(),hard)
            raise Captured()
        with patch.object(train.base,"run",side_effect=inspect):
            with self.assertRaises(Captured):train.fit_neural(cache,Path("/unused/output"),"nonlinear_additive",curated.configuration(),42)
        np.testing.assert_array_equal(cache["tensors"]["train"]["target"].numpy(),hard)


if __name__=="__main__":unittest.main()
