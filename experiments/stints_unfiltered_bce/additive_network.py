"""Feature-based additive player contributions, with no lineup interactions."""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn


class StintAdditive(nn.Module):
    """Assign each player a shared nonlinear scalar score, then add scores.

    A substitution changes the logit only through the departing/entering player
    scores, independently of every other teammate or opponent. Five-player
    scores are averaged to retain the existing experiment's pooling scale.
    Forward returns logits for soft-label BCE with targets 0, 0.5, and 1.
    """

    def __init__(self, feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
                 dropout=0.):
        super().__init__()
        widths = (feature_count, encoder_hidden_dim, embedding_dim)
        if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
               for value in widths):
            raise ValueError("Player feature and hidden widths must be positive integers")
        if (isinstance(dropout, bool) or not isinstance(dropout, Real)
                or not math.isfinite(dropout) or dropout != 0):
            raise ValueError("This additive baseline requires dropout=0")
        self.config = dict(feature_count=int(feature_count), encoder_hidden_dim=int(encoder_hidden_dim),
                           embedding_dim=int(embedding_dim), dropout=float(dropout))
        self.encoder = nn.Sequential(
            nn.Linear(feature_count, encoder_hidden_dim), nn.ReLU(),
            nn.Linear(encoder_hidden_dim, embedding_dim), nn.ReLU())
        # A shared scalar player bias would cancel between two five-player teams.
        self.player_head = nn.Linear(embedding_dim, 1, bias=False)
        self.home_bias = nn.Parameter(torch.zeros(()))

    def player_scores(self, players):
        """Map (..., features) player vectors independently to scalar scores."""
        if (not isinstance(players, torch.Tensor) or players.ndim < 1
                or players.shape[-1] != self.config["feature_count"]
                or not players.is_floating_point()):
            raise ValueError("Require floating player vectors with the configured feature width")
        return self.player_head(self.encoder(players)).squeeze(-1)

    def forward(self, home, away, *, venue_sign=1.):
        if (not isinstance(home, torch.Tensor) or not isinstance(away, torch.Tensor)
                or home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5, self.config["feature_count"])):
            raise ValueError("Require matching (batch, 5, features) lineup tensors")
        if (home.dtype != away.dtype or home.device != away.device
                or not home.is_floating_point() or not away.is_floating_point()):
            raise ValueError("Lineup tensors must share a floating dtype and device")
        if isinstance(venue_sign, bool) or not isinstance(venue_sign, Real) or venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be the scalar -1, 0, or 1")
        return (self.player_scores(home).mean(dim=1) - self.player_scores(away).mean(dim=1)
                + self.home_bias * venue_sign)
