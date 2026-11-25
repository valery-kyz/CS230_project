"""Additive lineup-strength baseline with no context or hidden layers."""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn


class StintLinear(nn.Module):
    """Soft-label logistic regression on the difference of lineup means.

    Each player receives the same 507 feature coefficients. The five player
    scores are averaged per team, their difference is taken, and a learned
    home bias is added. Forward returns logits for BCE targets 0, 0.5, and 1.
    """

    def __init__(self, feature_count=507):
        super().__init__()
        if isinstance(feature_count, bool) or not isinstance(feature_count, Integral) or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        self.config = {"feature_count": int(feature_count)}
        self.weight = nn.Parameter(torch.zeros(int(feature_count)))
        self.home_bias = nn.Parameter(torch.zeros(()))

    def logits_from_difference(self, difference, *, venue_sign=1.):
        """Score precomputed (batch, features) differences without re-pooling."""
        if difference.ndim != 2 or difference.shape[1] != self.config["feature_count"]:
            raise ValueError("Require (batch, features) lineup-mean differences")
        if venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        return difference @ self.weight + self.home_bias * venue_sign

    def forward(self, home, away, *, venue_sign=1.):
        if (home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5, self.config["feature_count"])):
            raise ValueError("Require matching (batch, 5, features) lineup tensors")
        difference = home.mean(dim=1) - away.mean(dim=1)
        return self.logits_from_difference(difference, venue_sign=venue_sign)
