"""No-context, order-invariant lineup attention with mean or four-query PMA.

Attention weights are shared between teams and between opponent directions.
PMA uses shared learned query slots whose outputs are concatenated, preserving
all slots in the scoring representation. Forward returns soft-label BCE logits.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn


class AttentionBlock(nn.Module):
    """Multi-head attention with post-norm residuals and a row-wise FFN."""

    def __init__(self, dropout=0., embedding_dim=32, attention_heads=4, ffn_hidden_dim=64):
        super().__init__()
        self.attention = nn.MultiheadAttention(embedding_dim, attention_heads,
                                               dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(embedding_dim, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, embedding_dim), nn.Dropout(dropout))
        self.ffn_norm = nn.LayerNorm(embedding_dim, eps=1e-5)

    def forward(self, query, context):
        attended, _ = self.attention(query, context, context, need_weights=False)
        hidden = self.attention_norm(query + self.attention_dropout(attended))
        return self.ffn_norm(hidden + self.ffn(hidden))


class PoolingByMultiheadAttention(nn.Module):
    """One set of learned seed queries attends to the five player states."""

    def __init__(self, query_count=4, embedding_dim=32, attention_heads=4,
                 ffn_hidden_dim=64, dropout=0.):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(query_count, embedding_dim))
        nn.init.xavier_uniform_(self.queries)
        self.block = AttentionBlock(dropout, embedding_dim, attention_heads, ffn_hidden_dim)

    def forward(self, states):
        queries = self.queries.unsqueeze(0).expand(states.shape[0], -1, -1)
        return self.block(queries, states)


class StintAttention(nn.Module):
    """Shared teammate/cross attention followed by mean pooling or shared PMA."""

    def __init__(self, feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
                 head_hidden_dims=(64, 32), dropout=0., attention_heads=4,
                 ffn_hidden_dim=64, pooling="mean", query_count=4):
        super().__init__()
        try:
            head_hidden_dims = tuple(head_hidden_dims)
        except TypeError as exc:
            raise ValueError("Require exactly two positive head widths") from exc
        widths = (feature_count, encoder_hidden_dim, embedding_dim, attention_heads,
                  ffn_hidden_dim, query_count, *head_hidden_dims)
        if len(head_hidden_dims) != 2 or any(
                isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in widths):
            raise ValueError("Layer widths, heads, and query count must be positive integers")
        if embedding_dim % attention_heads:
            raise ValueError("embedding_dim must be divisible by attention_heads")
        if (isinstance(dropout, bool) or not isinstance(dropout, Real)
                or not math.isfinite(dropout) or not 0 <= dropout < 1):
            raise ValueError("Require finite dropout in [0, 1)")
        if pooling not in ("mean", "pma"):
            raise ValueError("pooling must be mean or pma")
        self.config = dict(feature_count=int(feature_count), encoder_hidden_dim=int(encoder_hidden_dim),
            embedding_dim=int(embedding_dim), head_hidden_dims=[int(v) for v in head_hidden_dims],
            dropout=float(dropout), attention_heads=int(attention_heads), ffn_hidden_dim=int(ffn_hidden_dim),
            pooling=pooling, query_count=int(query_count))
        self.encoder = nn.Sequential(nn.Linear(feature_count, encoder_hidden_dim), nn.ReLU(),
                                     nn.Linear(encoder_hidden_dim, embedding_dim), nn.ReLU())
        self.teammate_attention = AttentionBlock(dropout, embedding_dim, attention_heads, ffn_hidden_dim)
        self.opponent_attention = AttentionBlock(dropout, embedding_dim, attention_heads, ffn_hidden_dim)
        # Construct the common backbone before either variant's pooling/head so
        # matching RNG seeds give bit-identical shared-backbone initializations.
        self.pma = (PoolingByMultiheadAttention(query_count, embedding_dim, attention_heads,
                                               ffn_hidden_dim, dropout) if pooling == "pma" else None)
        team_width = embedding_dim * (query_count if pooling == "pma" else 1)
        first, second = head_hidden_dims
        self.scorer = nn.Sequential(
            nn.Linear(4 * team_width, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout), nn.Linear(second, 1))
        self.home_bias = nn.Parameter(torch.zeros(()))

    def pool_team(self, states):
        """Return every PMA slot in learned query order, or the team mean."""
        return self.pma(states).flatten(start_dim=1) if self.pma is not None else states.mean(dim=1)

    @staticmethod
    def _pair(home, away):
        return torch.cat((home, away, home - away, home * away), dim=-1)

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
        home, away = self.encoder(home), self.encoder(away)
        home = self.teammate_attention(home, home)
        away = self.teammate_attention(away, away)
        # Both right-hand sides read the same pre-cross-attention states.
        home, away = self.opponent_attention(home, away), self.opponent_attention(away, home)
        home, away = self.pool_team(home), self.pool_team(away)
        return (self.scorer(self._pair(home, away))
                - self.scorer(self._pair(away, home))).squeeze(-1) + self.home_bias * venue_sign
