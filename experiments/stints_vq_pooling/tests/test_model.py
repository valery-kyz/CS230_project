"""Invariants for lineup-conditioned pooling over frozen player prototypes."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_vector_quantized.model import QuantizedStintMLP
from experiments.stints_vq_pooling.model import PooledQuantizedStintMLP


class PoolingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def parent_and_controls(self):
        torch.manual_seed(77)
        parent = QuantizedStintMLP(dropout=0.,num_prototypes=32)
        with torch.no_grad():
            parent.codebook.weight.copy_(torch.randn(32,32))
            parent.home_bias.fill_(.17)
        parent.eval()
        controls = {}
        for mode in ("mean","contextual"):
            torch.manual_seed(121)
            model = PooledQuantizedStintMLP(**parent.config,pooling=mode)
            missing,unexpected = model.load_state_dict(parent.state_dict(),strict=False)
            self.assertEqual(set(missing),{
                "pool_scorer.0.weight","pool_scorer.0.bias","pool_scorer.2.weight"})
            self.assertEqual(unexpected,[])
            controls[mode] = model.eval()
        return parent,controls

    def test_uniform_initialization_matches_parent_and_complete_control_weights(self):
        parent,controls = self.parent_and_controls()
        mean,contextual = controls["mean"],controls["contextual"]
        for name,value in mean.state_dict().items():
            torch.testing.assert_close(value,contextual.state_dict()[name],atol=0,rtol=0)
        home,away = torch.randn(7,5,507),torch.randn(7,5,507)
        with torch.inference_mode():
            expected = parent(home,away)
            for model in controls.values():
                torch.testing.assert_close(model(home,away),expected,atol=0,rtol=0)
                _,quantized = model.encode_assignments(home)
                pooled,weights = model.pool_quantized(quantized)
                torch.testing.assert_close(pooled,quantized.mean(dim=1),atol=0,rtol=0)
                torch.testing.assert_close(weights,torch.full((7,5),.2),atol=0,rtol=0)
                self.assertEqual(tuple(pooled.shape),(7,32))
                self.assertEqual(tuple(model.codebook.weight.shape),(32,32))
                self.assertEqual(model.scorer[0].in_features,128)

    def test_weights_use_lineup_context_preserve_equal_types_and_ignore_player_order(self):
        _,controls = self.parent_and_controls()
        model = controls["contextual"]
        # Only one hidden unit is active. It sees both the player's first feature
        # and the lineup mean, so the relative weights of two fixed players can
        # change when only their three teammates change.
        with torch.no_grad():
            model.pool_scorer[0].weight.zero_()
            model.pool_scorer[0].bias.zero_()
            model.pool_scorer[0].weight[0,0] = 1.
            model.pool_scorer[0].weight[0,32] = 1.
            model.pool_scorer[2].weight.zero_()
            model.pool_scorer[2].weight[0,0] = 2.
        vectors = torch.zeros(3,5,32)
        vectors[0,:,0] = torch.tensor([0.,1.,-1.,-1.,-1.])
        vectors[1,:,0] = torch.tensor([0.,1.,2.,2.,2.])
        vectors[2,:,0] = torch.tensor([0.,0.,1.,-1.,2.])
        pooled,weights = model.pool_quantized(vectors)
        self.assertTrue(bool((weights>0).all()))
        torch.testing.assert_close(weights.sum(dim=1),torch.ones(3),atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(pooled,(weights[...,None]*vectors).sum(dim=1),atol=1e-7,rtol=1e-6)
        self.assertNotAlmostEqual(float((weights[0,0]/weights[0,1]).detach()),
                                  float((weights[1,0]/weights[1,1]).detach()),places=4)
        self.assertEqual(float(weights[2,0].detach()),float(weights[2,1].detach()))
        order = [3,0,4,2,1]
        shuffled_pool,shuffled_weights = model.pool_quantized(vectors[:,order])
        torch.testing.assert_close(shuffled_pool,pooled,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(shuffled_weights,weights[:,order],atol=1e-6,rtol=1e-6)
        opponent = vectors.flip(0)
        expected = model.forward_quantized(vectors,opponent)
        shuffled = model.forward_quantized(vectors[:,order],opponent[:,[1,4,0,2,3]])
        torch.testing.assert_close(shuffled,expected,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(model.forward_quantized(opponent,vectors,venue_sign=-1),
                                  -expected,atol=1e-6,rtol=1e-6)

    def test_bce_trains_pool_and_head_while_prototype_encoder_stays_frozen(self):
        _,controls = self.parent_and_controls()
        model = controls["contextual"].train()
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.codebook.training)
        frozen = {name:value.detach().clone() for name,value in model.state_dict().items()
                  if name.startswith(("encoder.","codebook."))}
        for name,parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad,not name.startswith(("encoder.","codebook.")))
        home_ids = torch.arange(60).reshape(12,5)%32
        away_ids = (home_ids+7)%32
        home,away = model.codebook(home_ids),model.codebook(away_ids)
        target = torch.tensor([0.,.5,1.]*4)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.5)
        logits = model.forward_quantized(home,away)
        F.binary_cross_entropy_with_logits(logits,target).backward()
        for parameter in (model.pool_scorer[2].weight,model.scorer[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()),0.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model.forward_quantized(home,away),target).backward()
        self.assertGreater(float(model.pool_scorer[0].weight.grad.abs().sum()),0.)
        self.assertEqual(float(model.quantization_loss),0.)
        for name,parameter in model.named_parameters():
            if name.startswith(("encoder.","codebook.")):
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter,frozen[name],atol=0,rtol=0)

    def test_checkpoint_reload_and_input_validation(self):
        _,controls = self.parent_and_controls()
        model = controls["contextual"]
        with torch.no_grad():
            model.pool_scorer[2].weight.normal_(std=.3)
        home,away = torch.randn(4,5,507),torch.randn(4,5,507)
        expected = model(home,away).detach()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"pooling.pt"
            torch.save(dict(model_config=model.config,state_dict=model.state_dict()),path)
            saved = torch.load(path,weights_only=True,map_location="cpu")
            restored = PooledQuantizedStintMLP(**saved["model_config"]).eval()
            restored.load_state_dict(saved["state_dict"],strict=True)
            self.assertEqual(restored.config["pooling"],"contextual")
            torch.testing.assert_close(restored(home,away),expected,atol=0,rtol=0)
            _,vectors = model.encode_assignments(home)
            _,original_weights = model.pool_quantized(vectors)
            _,restored_weights = restored.pool_quantized(vectors)
            torch.testing.assert_close(restored_weights,original_weights,atol=0,rtol=0)
        for config in ({"pooling":"franchise"},{"pool_hidden_dim":0},{"pool_hidden_dim":True}):
            with self.subTest(config=config),self.assertRaises(ValueError):
                PooledQuantizedStintMLP(**config)
        invalid = (torch.randn(2,4,32),torch.randn(2,5,31),torch.full((2,5,32),float("nan")))
        for vectors in invalid:
            with self.assertRaises(ValueError):
                model.pool_quantized(vectors)


if __name__ == "__main__":
    unittest.main()
