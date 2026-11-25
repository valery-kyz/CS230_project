"""Controls for additivity, convergence, preprocessing and test isolation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from project.data_pipeline.features import fit_preprocessor,transform
from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import train,run
from experiments.stints_curated_features.model import LinearAdditive,NonlinearAdditive


class AdditiveModelTests(unittest.TestCase):
    def test_player_contributions_do_not_depend_on_teammate_or_opponent(self):
        torch.manual_seed(3)
        home,away=torch.randn(7,5,4),torch.randn(7,5,4)
        replacement=torch.randn(7,4)
        for cls in (LinearAdditive,NonlinearAdditive):
            model=cls(4)
            if cls is LinearAdditive:
                with torch.no_grad():model.scorer.weight.normal_()
            before=model(home,away)
            changed=home.clone();changed[:,0]=replacement
            delta=model(changed,away)-before
            other_away=torch.randn_like(away)
            torch.testing.assert_close(model(changed,other_away)-model(home,other_away),delta,atol=2e-7,rtol=2e-6)
            other_home=home.clone();other_home[:,1:]=torch.randn_like(other_home[:,1:])
            other_changed=other_home.clone();other_changed[:,0]=replacement
            torch.testing.assert_close(model(other_changed,away)-model(other_home,away),delta,atol=2e-7,rtol=2e-6)

    def test_order_independence_and_team_swap(self):
        torch.manual_seed(6)
        home,away=torch.randn(8,5,6),torch.randn(8,5,6)
        for cls in (LinearAdditive,NonlinearAdditive):
            model=cls(6)
            with torch.no_grad():model.home_bias.fill_(.3)
            torch.testing.assert_close(model(home,away),model(home[:,[4,2,0,1,3]],away[:,[1,3,4,0,2]]))
            torch.testing.assert_close(model(home,away,venue_sign=1),-model(away,home,venue_sign=-1))


class CuratedTrainingTests(unittest.TestCase):
    def test_preprocessing_subset_commutes_without_refitting(self):
        values=np.array([[1.,2.,np.nan,5.],[2.,2.,4.,6.],[3.,2.,8.,9.]],np.float32)
        state=fit_preprocessor(values,["a","b","c","d"],clip_percentiles=(3.,97.))
        reduced=train.subset_preprocessing(state,["d","a","c"],[3,0,2])
        np.testing.assert_array_equal(transform(values,state)[:,[3,0,2]],transform(values[:,[3,0,2]],reduced))

    def test_linear_fit_converges_without_test_outcomes(self):
        rng=np.random.default_rng(9)
        profiles=torch.from_numpy(rng.normal(size=(35,4)).astype(np.float32))
        def part(n):
            home=np.stack([rng.choice(35,5,replace=False) for _ in range(n)]).astype(np.int64)
            away=np.stack([rng.choice(35,5,replace=False) for _ in range(n)]).astype(np.int64)
            score=profiles.numpy()[home].mean(1)[:,0]-profiles.numpy()[away].mean(1)[:,0]
            target=(rng.random(n)<1/(1+np.exp(-2*score-.15))).astype(np.float32)
            return dict(home_indices=home,away_indices=away,target=target,row_indices=np.arange(n,dtype=np.int64))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cache=dict(directory=root/"data",profiles=profiles,partitions=dict(train=part(500),dev=part(200)),
                spec=dict(feature_count=4,feature_names=list("abcd"),indices=[0,1,2,3],path="synthetic",sha256="fixture"),
                manifest=dict(feature_names=list("abcd")),preprocessing={},input_sha256={})
            result=train.fit_linear(cache,root/"fit","linear_l2_1e-03",train.configuration(dict(threads=1)),42)
            self.assertTrue(result["converged"])
            self.assertLessEqual(result["gradient_inf_norm"],1e-6)
            self.assertGreater(result["best_optimizer_steps"],0)
            self.assertFalse(result["test_evaluated"])
            self.assertNotIn("test",result)
            self.assertLess(result["train"]["model"]["bce"],result["train"]["constant_baseline"]["bce"])

    def test_incomplete_matrix_blocks_every_test_evaluator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with patch.object(train,"evaluate_test") as evaluate:
                with self.assertRaises(ValueError):
                    run.evaluate_all(root,root/"data",root/"selection.json",train.configuration(),counts=(120,),seeds=(42,))
                evaluate.assert_not_called()

    def test_feature_count_recommendation_uses_preregistered_dev_tolerance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for policy in run.POLICIES:
                for count in (120,180):
                    for candidate in train.CANDIDATES:
                        directory=root/policy/f"features_{count}"/candidate/"seed_42"
                        directory.mkdir(parents=True)
                        dev=.691 if count==120 else .69095
                        base.write_json(directory/"metrics.json",dict(dev=dict(model=dict(bce=dev)),
                            test=dict(model=dict(bce=.01 if count==180 else .99))))
            chosen=run.dev_selection(root,counts=(120,180),seeds=(42,))
            for info in chosen["policies"].values():
                self.assertEqual(info["strict_best"]["feature_count"],180)
                self.assertEqual(info["recommended"]["feature_count"],120)
            self.assertFalse(chosen["test_used_for_selection"])

    def test_feature_selection_cannot_claim_held_out_or_outcome_based_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            path=root/"selection.json"
            base.write_json(path,dict(feature_selection_uses_outcomes=True,dev_opened=False,
                                      test_opened=False,reference_policy="chronological_game"))
            with self.assertRaises(ValueError):run.verify_selection(path,root)


if __name__=="__main__":unittest.main()
