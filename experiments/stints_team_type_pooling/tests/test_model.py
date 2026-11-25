"""Direct type/team pooling gradients and fixed-profile invariants."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_vector_quantized.model import QuantizedStintMLP
from experiments.stints_team_type_pooling.model import TeamTypePoolingMLP


class TeamTypePoolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def parent_and_controls(self):
        torch.manual_seed(71)
        parent = QuantizedStintMLP(dropout=0.,num_prototypes=32)
        with torch.no_grad():
            parent.codebook.weight.copy_(torch.randn(32,32))
            parent.home_bias.fill_(.13)
        controls = {}
        for mode in ("mean","composition","team_composition"):
            torch.manual_seed(109)
            model = TeamTypePoolingMLP(**parent.config,num_teams=4,pooling=mode)
            missing,unexpected = model.load_state_dict(parent.state_dict(),strict=False)
            self.assertEqual(set(missing),{"type_interactions","team_type_bias.weight"})
            self.assertEqual(unexpected,[])
            controls[mode] = model.eval()
        return parent.eval(),controls

    def test_initial_states_match_and_uniform_pooling_preserves_parent_predictions(self):
        parent,controls = self.parent_and_controls()
        reference = controls["mean"].state_dict()
        home = torch.arange(35).reshape(7,5)%32
        away = (home+9)%32
        teams = torch.tensor([1,2,3,1,2,3,1])
        with torch.inference_mode():
            home_vectors,away_vectors = parent.codebook(home),parent.codebook(away)
            pooled_home,pooled_away = home_vectors.mean(1),away_vectors.mean(1)
            expected = (parent.scorer(parent._pair(pooled_home,pooled_away))
                        -parent.scorer(parent._pair(pooled_away,pooled_home))).squeeze(-1)+parent.home_bias
            for model in controls.values():
                for name,value in reference.items():
                    torch.testing.assert_close(value,model.state_dict()[name],atol=0,rtol=0)
                pooled,weights = model.pool_types(home,teams[:,None])
                self.assertEqual(tuple(pooled.shape),(7,32))
                self.assertEqual(tuple(model.codebook.weight.shape),(32,32))
                self.assertEqual(tuple(model.type_interactions.shape),(32,32))
                self.assertEqual(tuple(model.team_type_bias.weight.shape),(4,32))
                self.assertEqual(model.scorer[0].in_features,128)
                torch.testing.assert_close(weights,torch.full((7,5),.2),atol=0,rtol=0)
                torch.testing.assert_close(pooled,pooled_home,atol=0,rtol=0)
                torch.testing.assert_close(model.forward_types(home,away,teams,teams),expected,atol=0,rtol=0)

    def test_composition_and_team_parameters_change_weights_with_oov_masked(self):
        _,controls = self.parent_and_controls()
        model = controls["team_composition"]
        lineups = torch.tensor([[0,1,2,2,2],[0,1,3,3,3],[0,0,1,2,3]])
        with torch.no_grad():
            model.type_interactions[0,2] = 2.
            model.team_type_bias.weight[1,0] = 1.
            model.team_type_bias.weight[2,0] = -1.
        _,weights = model.pool_types(lineups,torch.ones(3,dtype=torch.long))
        self.assertTrue(bool((weights>0).all()))
        torch.testing.assert_close(weights.sum(1),torch.ones(3),atol=1e-7,rtol=1e-6)
        self.assertGreater(float((weights[0,0]/weights[0,1]).detach()),
                           float((weights[1,0]/weights[1,1]).detach()))
        self.assertEqual(float(weights[2,0].detach()),float(weights[2,1].detach()))
        same_lineup = lineups[:1].expand(2,-1)
        _,different_teams = model.pool_types(same_lineup,torch.tensor([1,2]))
        self.assertGreater(float(different_teams[0,0].detach()),float(different_teams[1,0].detach()))
        unknown = torch.zeros(3,dtype=torch.long)
        _,expected_unknown = model.pool_types(lineups,unknown)
        with torch.no_grad():
            model.team_type_bias.weight[0].copy_(torch.linspace(-100.,100.,32))
        _,after = model.pool_types(lineups,unknown)
        torch.testing.assert_close(after,expected_unknown,atol=0,rtol=0)
        _,without_team_argument = model.pool_types(lineups)
        torch.testing.assert_close(without_team_argument,expected_unknown,atol=0,rtol=0)
        composition = controls["composition"]
        composition.load_state_dict(model.state_dict())
        _,one = composition.pool_types(lineups,torch.ones(3,dtype=torch.long))
        _,two = composition.pool_types(lineups,torch.full((3,),2,dtype=torch.long))
        torch.testing.assert_close(one,two,atol=0,rtol=0)

    def test_direct_gradients_train_both_pool_tables_without_unfreezing_profiles(self):
        _,controls = self.parent_and_controls()
        model = controls["team_composition"].train()
        before = {name:value.detach().clone() for name,value in model.state_dict().items()
                  if name.startswith(("encoder.","codebook."))}
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.codebook.training)
        home = torch.arange(60).reshape(12,5)%32
        away = (home+7)%32
        home_teams = torch.tensor([0,1,2,3]*3)
        away_teams = torch.tensor([2,3,1,0]*3)
        target = torch.tensor([0.,.5,1.]*4)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.5)
        loss = F.binary_cross_entropy_with_logits(model.forward_types(home,away,home_teams,away_teams),target)
        loss.backward()
        for parameter in (model.type_interactions,model.team_type_bias.weight,model.scorer[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()),0.)
        torch.testing.assert_close(model.team_type_bias.weight.grad[0],torch.zeros(32),atol=0,rtol=0)
        optimizer.step()
        self.assertGreater(float(model.type_interactions.detach().abs().sum()),0.)
        self.assertGreater(float(model.team_type_bias.weight.detach().abs().sum()),0.)
        for name,parameter in model.named_parameters():
            if name.startswith(("encoder.","codebook.")):
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter,before[name],atol=0,rtol=0)

    def test_permutations_swap_and_checkpoint_reload_preserve_semantics(self):
        _,controls = self.parent_and_controls()
        model = controls["team_composition"]
        with torch.no_grad():
            model.type_interactions.normal_(std=.4)
            model.team_type_bias.weight[1:].normal_(std=.3)
        home = torch.tensor([[0,1,1,2,3],[4,5,6,7,8],[9,10,11,12,13]])
        away = (home+14)%32
        home_teams,away_teams = torch.tensor([1,2,3]),torch.tensor([2,3,1])
        order = [4,2,0,3,1]
        pooled,weights = model.pool_types(home,home_teams)
        permuted,permuted_weights = model.pool_types(home[:,order],home_teams)
        torch.testing.assert_close(pooled,permuted,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(permuted_weights,weights[:,order],atol=1e-6,rtol=1e-6)
        expected = model.forward_types(home,away,home_teams,away_teams).detach()
        torch.testing.assert_close(model.forward_types(home[:,order],away[:,[1,4,0,2,3]],home_teams,away_teams),
                                  expected,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(model.forward_types(away,home,away_teams,home_teams,venue_sign=-1),
                                  -expected,atol=1e-6,rtol=1e-6)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"best.pt"
            torch.save(dict(model_config=model.config,state_dict=model.state_dict()),path)
            checkpoint = torch.load(path,weights_only=True,map_location="cpu")
            restored = TeamTypePoolingMLP(**checkpoint["model_config"]).eval()
            restored.load_state_dict(checkpoint["state_dict"],strict=True)
            torch.testing.assert_close(restored.forward_types(home,away,home_teams,away_teams),expected,atol=0,rtol=0)
            _,restored_weights = restored.pool_types(home,home_teams)
            torch.testing.assert_close(restored_weights,weights,atol=0,rtol=0)

    def test_invalid_pooling_configuration_and_ids_are_rejected(self):
        for config in ({"num_teams":0},{"num_teams":True},{"pooling":"unshared"}):
            with self.subTest(config=config),self.assertRaises(ValueError):
                TeamTypePoolingMLP(**config)
        _,controls = self.parent_and_controls()
        model = controls["team_composition"]
        types = torch.arange(10).reshape(2,5)
        for invalid in (types.float(),types[:,:4],torch.full((2,5),32),torch.full((2,5),-1)):
            with self.assertRaises(ValueError):
                model.pool_types(invalid,torch.ones(2,dtype=torch.long))
        for invalid in (torch.tensor([-1,1]),torch.tensor([1,4]),torch.ones(3,dtype=torch.long)):
            with self.assertRaises(ValueError):
                model.pool_types(types,invalid)


if __name__ == "__main__":
    unittest.main()
