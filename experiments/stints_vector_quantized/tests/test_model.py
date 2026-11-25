"""Hard prototype sharing and differentiable learning for stint quantization."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from experiments.stints_vector_quantized.model import QuantizedStintMLP


class QuantizedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(123)

    def initialized_model(self, count=32):
        model = QuantizedStintMLP(dropout=0.,num_prototypes=count)
        profiles = torch.randn(128,507)
        information = model.initialize_codebook(profiles,seed=17)
        self.assertIsInstance(information,dict)
        return model,profiles

    def test_exact_hard_assignment_uses_at_most_32_shared_vectors(self):
        model,profiles = self.initialized_model()
        model.eval()
        self.assertEqual(tuple(model.codebook.weight.shape),(32,32))
        identifiers,quantized = model.encode_assignments(profiles)
        self.assertEqual(identifiers.dtype,torch.int64)
        self.assertEqual(tuple(identifiers.shape),(128,))
        self.assertEqual(tuple(quantized.shape),(128,32))
        self.assertGreaterEqual(int(identifiers.min()),0)
        self.assertLess(int(identifiers.max()),32)
        self.assertLessEqual(len(torch.unique(quantized,dim=0)),32)
        torch.testing.assert_close(quantized,model.codebook.weight[identifiers],atol=0,rtol=0)
        encoded = model.encoder(profiles)
        nearest = torch.cdist(encoded,model.codebook.weight).square().argmin(dim=-1)
        torch.testing.assert_close(identifiers,nearest,atol=0,rtol=0)
        # The same code is an exact shared vector, rather than merely a nearby value.
        for code in torch.unique(identifiers):
            members = quantized[identifiers==code]
            torch.testing.assert_close(members,members[:1].expand_as(members),atol=0,rtol=0)
        # Distinct raw profiles assigned the same prototype must be interchangeable
        # in the actual prediction path, rather than only in an inspection helper.
        code = next(code for code in torch.unique(identifiers) if int((identifiers==code).sum())>=2)
        positions = torch.nonzero(identifiers==code).flatten()[:2]
        first = profiles[positions[0]].expand(1,5,507)
        second = profiles[positions[1]].expand(1,5,507)
        opponent = profiles[:5][None]
        captured = []
        handle = model.scorer.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].detach().clone()))
        try:
            first_logit = model(first,opponent)
            second_logit = model(second,opponent)
        finally:
            handle.remove()
        torch.testing.assert_close(captured[0],captured[2],atol=0,rtol=0)
        torch.testing.assert_close(first_logit,second_logit,atol=0,rtol=0)

    def test_bce_and_quantization_train_encoder_codebook_and_prediction_head(self):
        model,_ = self.initialized_model()
        home,away = torch.randn(12,5,507),torch.randn(12,5,507)
        targets = torch.tensor([0.,.5,1.]*4)
        logits = model(home,away)
        bce = F.binary_cross_entropy_with_logits(logits,targets)
        self.assertEqual(tuple(model.quantization_loss.shape),())
        self.assertTrue(torch.isfinite(model.quantization_loss).item())
        self.assertGreaterEqual(model.quantization_loss.item(),0.)
        (bce+model.quantization_loss).backward()
        for parameter in (model.encoder[0].weight,model.codebook.weight,model.scorer[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertGreater(parameter.grad.abs().sum().item(),0.)
        # BCE reaches the continuous encoder through the straight-through assignment.
        model.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(home,away),targets).backward()
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(),0.)

    def test_permutation_swap_and_state_reload_preserve_predictions(self):
        model,_ = self.initialized_model()
        model.eval()
        with torch.no_grad():
            model.home_bias.fill_(.3)
        home,away = torch.randn(7,5,507),torch.randn(7,5,507)
        expected = model(home,away).detach()
        permuted = model(home[:,[3,0,4,2,1]],away[:,[1,4,2,0,3]])
        torch.testing.assert_close(permuted,expected,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(model(away,home,venue_sign=-1),-expected,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(model(home,home),torch.full((7,),.3),atol=1e-6,rtol=1e-5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"checkpoint.pt"
            torch.save(dict(config=model.config,state_dict=model.state_dict()),path)
            saved = torch.load(path,weights_only=True,map_location="cpu")
            restored = QuantizedStintMLP(**saved["config"]).eval()
            restored.load_state_dict(saved["state_dict"],strict=True)
            torch.testing.assert_close(restored(home,away),expected,atol=0,rtol=0)
            before_ids,before_values = model.encode_assignments(home)
            after_ids,after_values = restored.encode_assignments(home)
            torch.testing.assert_close(after_ids,before_ids,atol=0,rtol=0)
            torch.testing.assert_close(after_values,before_values,atol=0,rtol=0)

    def test_initialization_is_deterministic_and_validates_data_and_configuration(self):
        model = QuantizedStintMLP(dropout=0.,num_prototypes=4)
        profiles = torch.randn(48,507)
        original = profiles.clone()
        model.initialize_codebook(profiles,seed=5)
        first = model.codebook.weight.detach().clone()
        model.initialize_codebook(profiles,seed=5)
        torch.testing.assert_close(model.codebook.weight,first,atol=0,rtol=0)
        torch.testing.assert_close(profiles,original,atol=0,rtol=0)
        with self.assertRaises(ValueError):
            model.initialize_codebook(torch.zeros(48,507),seed=5)
        with self.assertRaises(ValueError):
            model(torch.randn(2,4,507),torch.randn(2,4,507))
        invalid = ({"num_prototypes":0},{"num_prototypes":True},
                   {"commitment":float("nan")},{"commitment":-.1},
                   {"vq_weight":float("inf")},{"vq_weight":-1},
                   {"feature_count":True},{"embedding_dim":0})
        for config in invalid:
            with self.subTest(config=config),self.assertRaises(ValueError):
                QuantizedStintMLP(**config)

    def test_unused_prototypes_are_reseeded_without_changing_encoder_or_active_codebook(self):
        model,profiles = self.initialized_model()
        encoder_before = {name:value.detach().clone() for name,value in model.encoder.state_dict().items()}
        profiles_before = profiles.clone()
        with torch.no_grad():
            model.codebook.weight.zero_()
        result = model.refresh_unused_codebook(profiles)
        self.assertEqual(result["occupied_before"],1)
        self.assertEqual(result["occupied_after"],32)
        self.assertEqual(len(result["dead_codes_before"]),31)
        self.assertTrue(result["changed_rows"])
        self.assertEqual(len(result["counts"]),32)
        self.assertTrue(all(count>0 for count in result["counts"]))
        identifiers,_ = model.encode_assignments(profiles)
        self.assertEqual(len(torch.unique(identifiers)),32)
        for name,value in model.encoder.state_dict().items():
            torch.testing.assert_close(value,encoder_before[name],atol=0,rtol=0)
        torch.testing.assert_close(profiles,profiles_before,atol=0,rtol=0)
        centers = model.codebook.weight.detach().clone()
        already_populated = model.refresh_unused_codebook(profiles)
        self.assertEqual(already_populated["changed_rows"],[])
        torch.testing.assert_close(model.codebook.weight,centers,atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
