"""Hard, learned player prototypes in the fixed-statistics stint MLP."""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.stints_unfiltered_bce.network import StintMLP


class QuantizedStintMLP(StintMLP):
    """Replace each continuous player state with one shared codebook vector.

    The forward value is exactly a dictionary lookup. A straight-through
    estimator sends the outcome gradient to the encoder; the dictionary and
    commitment objectives train the codebook and encoder respectively.
    Initialization/reseeding must receive training profiles only.
    """

    def __init__(self, feature_count=507, dropout=0., encoder_hidden_dim=64,
                 embedding_dim=32, head_hidden_dims=(64, 32), num_prototypes=32,
                 commitment=.25, vq_weight=1.):
        super().__init__(feature_count=feature_count, dropout=dropout,
            encoder_hidden_dim=encoder_hidden_dim, embedding_dim=embedding_dim,
            head_hidden_dims=head_hidden_dims)
        if isinstance(num_prototypes, bool) or not isinstance(num_prototypes, Integral) or num_prototypes < 1:
            raise ValueError("Require a positive integer number of prototypes")
        for name, value in (("commitment", commitment), ("vq_weight", vq_weight)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"Require finite nonnegative {name}")
        self.config.update(num_prototypes=int(num_prototypes), commitment=float(commitment),
                           vq_weight=float(vq_weight))
        self.codebook = nn.Embedding(int(num_prototypes), int(embedding_dim))
        nn.init.normal_(self.codebook.weight, std=.05)
        self.register_buffer("_quantization_loss", torch.tensor(0.), persistent=False)

    @property
    def quantization_loss(self):
        return self._quantization_loss

    def _nearest(self, encoded):
        # Differences avoid cancellation in ||h||² + ||c||² - 2 h.c near a code.
        distances = (encoded.unsqueeze(-2)-self.codebook.weight).square().sum(dim=-1)
        indices = distances.argmin(dim=-1)
        return indices, self.codebook(indices)

    def encode_assignments(self, profiles):
        """Return code IDs and exact vectors, retaining all leading dimensions.

        No pooling, updates, or auxiliary-loss mutation occurs here. Caller can
        use torch.inference_mode() for an audit without autograd allocation.
        """
        if profiles.ndim < 1 or profiles.shape[-1] != self.config["feature_count"]:
            raise ValueError("Require player statistics with the configured feature width")
        return self._nearest(self.encoder(profiles))

    def forward(self, home, away, *, venue_sign=1.):
        if (home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5, self.config["feature_count"])):
            raise ValueError("Require matching (batch, 5, features) lineup tensors")
        if venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        encoded_home, encoded_away = self.encoder(home), self.encoder(away)
        _, quantized_home = self._nearest(encoded_home)
        _, quantized_away = self._nearest(encoded_away)
        encoded = torch.cat((encoded_home, encoded_away), dim=1)
        quantized = torch.cat((quantized_home, quantized_away), dim=1)
        dictionary = F.mse_loss(quantized, encoded.detach())
        commitment = F.mse_loss(encoded, quantized.detach())
        self._quantization_loss = self.config["vq_weight"]*(
            dictionary+self.config["commitment"]*commitment)
        # Parentheses are essential: subtraction is exactly zero in forward,
        # unlike h + stop_gradient(q-h), which can introduce profile-specific ULPs.
        hard_home = quantized_home.detach()+(encoded_home-encoded_home.detach())
        hard_away = quantized_away.detach()+(encoded_away-encoded_away.detach())
        pooled_home, pooled_away = hard_home.mean(dim=1), hard_away.mean(dim=1)
        return (self.scorer(self._pair(pooled_home, pooled_away))
                - self.scorer(self._pair(pooled_away, pooled_home))).squeeze(-1)+self.home_bias*venue_sign

    def _training_states(self, profiles):
        parameter = next(self.encoder.parameters())
        values = torch.as_tensor(profiles, dtype=parameter.dtype, device=parameter.device)
        if (values.ndim != 2 or not len(values) or values.shape[1] != self.config["feature_count"]
                or not bool(torch.isfinite(values).all())):
            raise ValueError("Require a finite nonempty training-profile matrix")
        with torch.inference_mode():
            encoded = self.encoder(values).detach().cpu().numpy()
        if not np.isfinite(encoded).all():
            raise ValueError("Training-profile encoder states must be finite")
        unique = np.unique(encoded, axis=0)
        if len(unique) < self.config["num_prototypes"]:
            raise ValueError("Need at least one distinct training state per prototype")
        return unique

    @staticmethod
    def _distances(values, centers):
        return np.square(values[:, None, :]-centers[None, :, :]).sum(axis=-1)

    def initialize_codebook(self, profiles, seed=42, iterations=40):
        """Deterministic k-means++/Lloyd initialization on training states only."""
        if (isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
                or isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1):
            raise ValueError("Require a nonnegative seed and positive k-means iterations")
        states = self._training_states(profiles)
        values = states.astype(np.float64)
        count = self.config["num_prototypes"]
        generator = np.random.default_rng(seed)
        centers = [values[int(generator.integers(len(values)))].copy()]
        nearest = np.square(values-centers[0]).sum(axis=1)
        while len(centers) < count:
            if not nearest.sum() > 0:
                raise ValueError("Insufficient distinct states for codebook initialization")
            index = int(generator.choice(len(values), p=nearest/nearest.sum()))
            centers.append(values[index].copy())
            nearest = np.minimum(nearest, np.square(values-centers[-1]).sum(axis=1))
        centers = np.stack(centers)
        completed = 0
        for step in range(iterations):
            distances = self._distances(values, centers)
            assigned = distances.argmin(axis=1)
            updated = centers.copy()
            residual = distances[np.arange(len(values)), assigned]
            for code in range(count):
                members = values[assigned == code]
                if len(members):
                    updated[code] = members.mean(axis=0)
                else:
                    index = int(residual.argmax())
                    updated[code] = values[index]
                    residual[index] = -1
            completed = step+1
            converged = np.array_equal(updated, centers)
            centers = updated
            if converged:
                break
        with torch.no_grad():
            self.codebook.weight.copy_(torch.as_tensor(centers, dtype=self.codebook.weight.dtype,
                                                       device=self.codebook.weight.device))
        refreshed = self.refresh_unused_codebook(profiles)
        with torch.inference_mode():
            indices, quantized = self._nearest(torch.as_tensor(states, dtype=self.codebook.weight.dtype,
                                                               device=self.codebook.weight.device))
            counts = torch.bincount(indices, minlength=count).cpu().tolist()
            inertia = float((quantized-torch.as_tensor(states, device=quantized.device)).square().sum(-1).mean())
        return dict(method="training-state k-means++ and Lloyd", seed=int(seed), iterations=completed,
            distinct_training_states=len(states), occupied_codes=int(sum(value > 0 for value in counts)),
            counts=counts, mean_squared_distance=inertia, post_initialization_refresh=refreshed)

    def refresh_unused_codebook(self, profiles):
        """Reseed unused codes using training states, preserving learned weights.

        Usually only inactive rows change. A guarded farthest-point fallback
        gives every code an exact training-state anchor if inactive centers
        repeatedly appear. Return changed_rows so an optimizer can clear its
        moments for those rows after the caller invokes this between epochs.
        """
        states = self._training_states(profiles)
        values = states.astype(np.float64)
        original = self.codebook.weight.detach().cpu().numpy().copy()
        centers = original.astype(np.float64)
        count = len(centers)
        assigned = self._distances(values, centers).argmin(axis=1)
        counts = np.bincount(assigned, minlength=count)
        initial_dead = np.flatnonzero(counts == 0).tolist()
        occupied_before = int(np.count_nonzero(counts))
        fallback = False
        for _ in range(4*count):
            if np.all(counts > 0):
                break
            distances = self._distances(values, centers)
            residual = distances.min(axis=1)
            code = int(np.flatnonzero(counts == 0)[0])
            centers[code] = values[int(residual.argmax())]
            assigned = self._distances(values, centers).argmin(axis=1)
            counts = np.bincount(assigned, minlength=count)
        if np.any(counts == 0):
            fallback = True
            first = int(np.square(values-values.mean(axis=0)).sum(axis=1).argmin())
            chosen = [values[first].copy()]
            residual = np.square(values-chosen[0]).sum(axis=1)
            while len(chosen) < count:
                chosen.append(values[int(residual.argmax())].copy())
                residual = np.minimum(residual, np.square(values-chosen[-1]).sum(axis=1))
            centers = np.stack(chosen)
        changed = np.flatnonzero(np.any(centers.astype(original.dtype) != original, axis=1)).tolist()
        with torch.no_grad():
            self.codebook.weight.copy_(torch.as_tensor(centers, dtype=self.codebook.weight.dtype,
                                                       device=self.codebook.weight.device))
        # Check occupancy with the same float32 nearest-code implementation used
        # by model inference, rather than relying only on the float64 initializer.
        with torch.inference_mode():
            indices, _ = self._nearest(torch.as_tensor(states, dtype=self.codebook.weight.dtype,
                                                        device=self.codebook.weight.device))
            final_counts = torch.bincount(indices, minlength=count).cpu().tolist()
        if not all(value > 0 for value in final_counts):
            raise RuntimeError("Could not populate every prototype from distinct training states")
        return dict(changed_rows=changed, dead_codes_before=initial_dead, occupied_before=occupied_before,
                    occupied_after=int(sum(value > 0 for value in final_counts)), counts=final_counts,
                    distinct_training_states=len(states), fallback_reinitialized=fallback)
