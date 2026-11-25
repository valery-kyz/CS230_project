"""Five-player mean-pooling MLP with no score, clock, or duration inputs."""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn


class StintMLP(nn.Module):
    """Compare two lineups using a shared player encoder and shared scorer.

    Forward returns logits for BCE with targets loss=0, tie=0.5, win=1.
    Sigmoid therefore gives an expected outcome score rather than a separate
    win/tie/loss distribution. The learned home bias is retained from the
    reference architecture; there are no additional context inputs.
    """

    def __init__(self, feature_count=507, dropout=.1, encoder_hidden_dim=64,
                 embedding_dim=32, head_hidden_dims=(64, 32)):
        super().__init__()
        try:
            head_hidden_dims = tuple(head_hidden_dims)
        except TypeError as exc:
            raise ValueError("Require exactly two positive head widths") from exc
        widths = (feature_count, encoder_hidden_dim, embedding_dim, *head_hidden_dims)
        if len(head_hidden_dims) != 2 or any(
                isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in widths):
            raise ValueError("Layer widths must be positive integers; require two head widths")
        if (isinstance(dropout, bool) or not isinstance(dropout, Real)
                or not math.isfinite(dropout) or not 0 <= dropout < 1):
            raise ValueError("Require finite dropout in [0, 1)")
        self.config = dict(feature_count=int(feature_count), dropout=float(dropout),
                           encoder_hidden_dim=int(encoder_hidden_dim), embedding_dim=int(embedding_dim),
                           head_hidden_dims=[int(v) for v in head_hidden_dims])
        self.encoder = nn.Sequential(
            nn.Linear(feature_count, encoder_hidden_dim), nn.ReLU(),
            nn.Linear(encoder_hidden_dim, embedding_dim), nn.ReLU())
        first, second = head_hidden_dims
        self.scorer = nn.Sequential(
            nn.Linear(4 * embedding_dim, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout), nn.Linear(second, 1))
        self.home_bias = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _pair(home, away):
        return torch.cat((home, away, home - away, home * away), dim=-1)

    def forward(self, home, away, *, venue_sign=1.):
        if (home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5, self.config["feature_count"])):
            raise ValueError("Require matching (batch, 5, features) lineup tensors")
        if venue_sign not in (-1, 0, 1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        home = self.encoder(home).mean(dim=1)
        away = self.encoder(away).mean(dim=1)
        return (self.scorer(self._pair(home, away))
                - self.scorer(self._pair(away, home))).squeeze(-1) + self.home_bias * venue_sign
