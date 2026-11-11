"""Five-player mean-pooling BCE MLP with starting score/clock context."""
from numbers import Integral

import torch
from torch import nn


class StintMLP(nn.Module):
    def __init__(self, feature_count=507, dropout=.1, encoder_hidden_dim=64,
                 embedding_dim=32, head_hidden_dims=(64, 32)):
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
        self.scorer = nn.Sequential(nn.Linear(4 * embedding_dim + 2, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout), nn.Linear(second, 1))
        self.home_bias = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _pair(home, away, context):
        return torch.cat((home, away, home-away, home*away, context), dim=-1)

    def forward(self, home, away, context, *, venue_sign=1.):
        """Context is [starting home margin / 20, elapsed game minutes / 48]."""
        if (home.ndim != 3 or home.shape != away.shape or tuple(home.shape[1:]) != (5, self.config['feature_count'])
                or context.shape != (len(home), 2)):
            raise ValueError("Require (batch, 5, features) teams and (batch, 2) context")
        if venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        home, away = self.encoder(home).mean(1), self.encoder(away).mean(1)
        reverse = torch.stack((-context[:, 0], context[:, 1]), dim=-1)
        return (self.scorer(self._pair(home, away, context))
                - self.scorer(self._pair(away, home, reverse))).squeeze(-1) + self.home_bias*venue_sign
