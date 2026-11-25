"""Stint pair scoring with attention over all coordinates of the outer product."""

from __future__ import annotations

from math import sqrt

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from experiments.stints_ridge_pairs.model import (
    LINEUP_SIZE,
    PLAYER_FEATURES,
    PLAYER_WIDTH,
    PairScores,
    _point_margin,
)


PAIR_WIDTH = 64
PROJECTION_RANK = 4
COORDINATE_TAG_WIDTH = 8
QUERY_KEY_WIDTH = 8
COORDINATE_COUNT = PLAYER_WIDTH**2
ORDERED_PAIR_CHUNK = 1024
CHECKPOINT_ORDERED_PAIRS = 8192


class OuterProductProjection(nn.Module):
    """A learned rank-four matrix for each of the 64 pair coordinates."""

    def __init__(self) -> None:
        super().__init__()
        factor_shape = (PAIR_WIDTH, PLAYER_WIDTH, PROJECTION_RANK)
        self.left_factors = nn.Parameter(torch.empty(factor_shape))
        self.right_factors = nn.Parameter(torch.empty(factor_shape))
        scale = 1 / sqrt(PLAYER_WIDTH * sqrt(PROJECTION_RANK))
        nn.init.normal_(self.left_factors, std=scale)
        nn.init.normal_(self.right_factors, std=scale)

    def uniform(self, players: Tensor, first: Tensor, second: Tensor) -> Tensor:
        # With unit gates the contraction factors across the two players.
        left = torch.einsum("na,kar->nkr", players, self.left_factors)
        right = torch.einsum("nb,kbr->nkr", players, self.right_factors)
        return (left[first] * right[second]).sum(dim=-1)

    def dense(self) -> Tensor:
        return torch.einsum("kar,kbr->abk", self.left_factors, self.right_factors).reshape(
            COORDINATE_COUNT, PAIR_WIDTH
        )


class FeatureAttention(nn.Module):
    """A globally normalized gate across the 64-by-64 coordinate grid."""

    def __init__(self) -> None:
        super().__init__()
        self.coordinate_tags = nn.Embedding(PLAYER_WIDTH, COORDINATE_TAG_WIDTH)
        self.query = self._channel_encoder()
        self.key = self._channel_encoder()
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    @staticmethod
    def _channel_encoder() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(1 + COORDINATE_TAG_WIDTH, 16),
            nn.GELU(),
            nn.Linear(16, QUERY_KEY_WIDTH),
        )

    def encode_channels(self, players: Tensor) -> tuple[Tensor, Tensor]:
        tags = self.coordinate_tags.weight.expand(len(players), -1, -1)
        channels = torch.cat((players.unsqueeze(-1), tags), dim=-1)
        return self.query(channels), self.key(channels)

    @staticmethod
    def gates(query: Tensor, key: Tensor) -> Tensor:
        logits = torch.bmm(query, key.transpose(1, 2)).flatten(1) / sqrt(QUERY_KEY_WIDTH)
        # A uniform distribution gives an unchanged outer product.
        return logits.softmax(dim=-1).mul(COORDINATE_COUNT)

    def _project_chunk(
        self, players: Tensor, query: Tensor, key: Tensor, weights: Tensor, first: Tensor, second: Tensor
    ) -> Tensor:
        outer = players[first, :, None] * players[second, None, :]
        weighted_outer = outer.flatten(1) * self.gates(query[first], key[second])
        return weighted_outer @ weights

    def forward(self, players: Tensor, first: Tensor, second: Tensor, weights: Tensor) -> Tensor:
        query, key = self.encode_channels(players)
        recompute = torch.is_grad_enabled() and first.numel() > CHECKPOINT_ORDERED_PAIRS
        outputs = []
        for left, right in zip(first.split(ORDERED_PAIR_CHUNK), second.split(ORDERED_PAIR_CHUNK)):
            args = (players, query, key, weights, left, right)
            projected = (
                checkpoint(self._project_chunk, *args, use_reentrant=False)
                if recompute
                else self._project_chunk(*args)
            )
            outputs.append(projected)
        return torch.cat(outputs, dim=0)


class StintOuterProductModel(nn.Module):
    """Add teammate and opponent pair rates to the frozen ridge prediction."""

    def __init__(self, attention: bool = False) -> None:
        super().__init__()
        self.player_encoder = nn.Sequential(
            nn.Linear(PLAYER_FEATURES, PLAYER_WIDTH),
            nn.GELU(),
            nn.Linear(PLAYER_WIDTH, PLAYER_WIDTH),
            nn.GELU(),
        )
        self.projection = OuterProductProjection()
        self.teammate = self._pair_head()
        self.opponent = self._pair_head()
        self.feature_attention = FeatureAttention() if attention else None
        pair_first, pair_second = torch.triu_indices(LINEUP_SIZE, LINEUP_SIZE, offset=1).unbind()
        self.register_buffer("pair_first", pair_first, persistent=False)
        self.register_buffer("pair_second", pair_second, persistent=False)

    @staticmethod
    def _pair_head() -> nn.Sequential:
        head = nn.Sequential(
            nn.Linear(PAIR_WIDTH, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def _pair_lookup(self, home: Tensor, away: Tensor, profile_count: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        first = torch.cat(
            (home[:, self.pair_first], away[:, self.pair_first], home.repeat_interleave(LINEUP_SIZE, dim=1)), dim=1
        )
        second = torch.cat(
            (home[:, self.pair_second], away[:, self.pair_second], away.repeat(1, LINEUP_SIZE)), dim=1
        )
        # One lookup per unordered profile pair, with directions restored after
        # scoring. Repeated player pairs within and across games share work.
        keys = torch.minimum(first, second) * profile_count + torch.maximum(first, second)
        unique, lookup = torch.unique(keys, return_inverse=True)
        low = unique.div(profile_count, rounding_mode="floor")
        high = unique.remainder(profile_count)
        return low, high, lookup, first <= second

    def _decompose_encoded(self, players: Tensor, home: Tensor, away: Tensor) -> PairScores:
        low, high, lookup, ascending = self._pair_lookup(home, away, len(players))
        first = torch.cat((low, high))
        second = torch.cat((high, low))
        if self.feature_attention is None:
            ordered = self.projection.uniform(players, first, second)
        else:
            ordered = self.feature_attention(players, first, second, self.projection.dense())

        teammate_forward, teammate_reverse = self.teammate(ordered).squeeze(-1).tensor_split(2)
        teammate_rates = (teammate_forward + teammate_reverse) * 0.5
        opponent_forward, opponent_reverse = self.opponent(ordered).squeeze(-1).tensor_split(2)
        opponent_rates = opponent_forward - opponent_reverse

        count = len(self.pair_first)
        home_rates = teammate_rates[lookup[:, :count]]
        away_rates = teammate_rates[lookup[:, count : 2 * count]]
        opponent_rates = opponent_rates[lookup[:, 2 * count :]]
        opponent_rates = torch.where(ascending[:, 2 * count :], opponent_rates, -opponent_rates)
        opponent_rates = opponent_rates.reshape(len(home), LINEUP_SIZE, LINEUP_SIZE)
        opponent_weights = torch.full_like(opponent_rates, 1.0 / LINEUP_SIZE**2)
        return PairScores(home_rates, away_rates, opponent_rates, opponent_weights)

    def decompose(self, home: Tensor, away: Tensor) -> PairScores:
        """Return pair rates for explicit batches of five player vectors per team."""
        if home.ndim != 3 or home.shape[1:] != (LINEUP_SIZE, PLAYER_FEATURES) or away.shape != home.shape:
            raise ValueError(f"home and away must have matching [batch, {LINEUP_SIZE}, {PLAYER_FEATURES}] shapes")
        profiles = torch.cat((home, away), dim=1).reshape(-1, PLAYER_FEATURES)
        indices = torch.arange(len(profiles), device=profiles.device).reshape(len(home), 2 * LINEUP_SIZE)
        return self._decompose_encoded(self.player_encoder(profiles), indices[:, :LINEUP_SIZE], indices[:, LINEUP_SIZE:])

    def decompose_profiles(self, profiles: Tensor, home_index: Tensor, away_index: Tensor) -> PairScores:
        """Score unique pairs of indexed profiles once per minibatch."""
        if profiles.ndim != 2 or profiles.shape[1] != PLAYER_FEATURES:
            raise ValueError(f"profiles must have shape [profiles, {PLAYER_FEATURES}]")
        if home_index.ndim != 2 or home_index.shape[1] != LINEUP_SIZE or away_index.shape != home_index.shape:
            raise ValueError(f"home_index and away_index must have matching [batch, {LINEUP_SIZE}] shapes")
        joined = torch.cat((home_index, away_index), dim=1)
        unique, lookup = torch.unique(joined, return_inverse=True)
        encoded = self.player_encoder(profiles[unique])
        return self._decompose_encoded(encoded, lookup[:, :LINEUP_SIZE], lookup[:, LINEUP_SIZE:])

    def forward(self, home: Tensor, away: Tensor, minutes: Tensor | float, ridge_rate: Tensor | float) -> Tensor:
        return _point_margin(self.decompose(home, away), minutes, ridge_rate)

    def forward_profiles(
        self,
        profiles: Tensor,
        home_index: Tensor,
        away_index: Tensor,
        minutes: Tensor | float,
        ridge_rate: Tensor | float,
    ) -> Tensor:
        return _point_margin(self.decompose_profiles(profiles, home_index, away_index), minutes, ridge_rate)
