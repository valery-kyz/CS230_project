"""Whole-game BCE MLP; actual player minutes weight team pooling."""
from numbers import Integral

import torch
from torch import nn


class WholeGameMLP(nn.Module):
    def __init__(self, feature_count=507, dropout=.25, encoder_hidden_dim=32,
                 embedding_dim=8, head_hidden_dims=(16, 8)):
        super().__init__()
        widths = (feature_count, encoder_hidden_dim, embedding_dim, *head_hidden_dims)
        if len(head_hidden_dims) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in widths):
            raise ValueError("Layer widths must be positive integers")
        if not 0 <= dropout < 1:
            raise ValueError("Require dropout in [0, 1)")
        self.config = dict(feature_count=int(feature_count), dropout=float(dropout),
                           encoder_hidden_dim=int(encoder_hidden_dim), embedding_dim=int(embedding_dim),
                           head_hidden_dims=list(head_hidden_dims))
        self.encoder = nn.Sequential(nn.Linear(feature_count, encoder_hidden_dim), nn.ReLU(),
                                     nn.Linear(encoder_hidden_dim, embedding_dim), nn.ReLU())
        first, second = head_hidden_dims
        self.scorer = nn.Sequential(nn.Linear(4 * embedding_dim, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout), nn.Linear(second, 1))
        self.home_bias = nn.Parameter(torch.zeros(()))

    def _pool(self, players, weights):
        active = weights.gt(0).unsqueeze(-1)
        encoded = self.encoder(torch.where(active, players, torch.zeros_like(players)))
        shares = weights / weights.sum(1, keepdim=True)
        return (encoded * shares.unsqueeze(-1)).sum(1)

    @staticmethod
    def _pair(home, away):
        return torch.cat((home, away, home-away, home*away), dim=-1)

    def forward(self, home, away, home_weights, away_weights, *, venue_sign=1.):
        """Return home-win logits; use sigmoid for probabilities."""
        if (home.ndim != 3 or home.shape != away.shape or home.shape[-1] != self.config['feature_count']
                or home_weights.shape != home.shape[:2] or away_weights.shape != away.shape[:2]):
            raise ValueError("Require matching (batch, players, features) inputs and (batch, players) weights")
        if venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        for players, weights in ((home, home_weights), (away, away_weights)):
            if not bool(torch.isfinite(weights).all() & weights.ge(0).all() & weights.sum(1).gt(0).all()
                        & torch.isfinite(weights.sum(1)).all()
                        & (torch.isfinite(players) | weights.eq(0).unsqueeze(-1)).all()):
                raise ValueError("Require finite active features and nonnegative minutes with positive team totals")
        home, away = self._pool(home, home_weights), self._pool(away, away_weights)
        return (self.scorer(self._pair(home, away))-self.scorer(self._pair(away, home))).squeeze(-1) + self.home_bias*venue_sign
