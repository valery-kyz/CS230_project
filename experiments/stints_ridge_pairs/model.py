"""Stint point-margin corrections from teammate and opponent pairs."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PLAYER_FEATURES = 507
PLAYER_WIDTH = 64
PAIR_CHANNELS = 4
LINEUP_SIZE = 5


class PairScores(NamedTuple):
    """Signed rates and the opponent-pair weights for a batch of lineups."""

    home_teammate_rates: Tensor
    away_teammate_rates: Tensor
    opponent_rates: Tensor
    opponent_weights: Tensor

    @property
    def correction_rate(self) -> Tensor:
        teammate_rate = self.home_teammate_rates.mean(dim=-1) - self.away_teammate_rates.mean(dim=-1)
        opponent_rate = (self.opponent_rates * self.opponent_weights).sum(dim=(-2, -1))
        return teammate_rate + opponent_rate


class PairScorer(nn.Module):
    """Project all 4,096 outer-product features before scoring each pair."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Parameter(torch.empty(PAIR_CHANNELS, PLAYER_WIDTH, PLAYER_WIDTH))
        for weights in self.projection:
            nn.init.xavier_uniform_(weights)
        self.score = nn.Sequential(nn.Linear(PAIR_CHANNELS, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def transform_left(self, left: Tensor) -> Tensor:
        weights = self.projection.transpose(0, 1).reshape(PLAYER_WIDTH, PAIR_CHANNELS * PLAYER_WIDTH)
        return (left @ weights).unflatten(-1, (PAIR_CHANNELS, PLAYER_WIDTH))

    @staticmethod
    def contract(transformed: Tensor, right: Tensor) -> Tensor:
        # Each channel is left[i]^T W[k] right[j], the dot product of W[k]
        # with the full outer product. Contract before expanding to all pairs.
        projected = transformed.transpose(1, 2) @ right.transpose(-1, -2).unsqueeze(1)
        return projected.permute(0, 2, 3, 1)


class OpponentPairAttention(nn.Module):
    """Weight the 25 opponent pairs using their features and both lineups."""

    def __init__(self) -> None:
        super().__init__()
        # These two affine terms form one hidden layer on the concatenated
        # pair features and lineup means. The lineup term is shared by all pairs.
        self.pair_hidden = nn.Linear(PAIR_CHANNELS, 16)
        self.lineup_hidden = nn.Linear(2 * PLAYER_WIDTH, 16, bias=False)
        self.output = nn.Linear(16, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, pair_features: Tensor, left: Tensor, right: Tensor) -> Tensor:
        lineup = torch.cat((left.mean(dim=1), right.mean(dim=1)), dim=-1)
        hidden = self.pair_hidden(pair_features) + self.lineup_hidden(lineup)[:, None, None, :]
        return self.output(F.relu(hidden)).squeeze(-1)


class StintPairModel(nn.Module):
    """Add learned pair rates to a frozen ridge rate, then apply stint duration."""

    def __init__(self, attention: bool = False) -> None:
        super().__init__()
        self.player_encoder = nn.Sequential(
            nn.Linear(PLAYER_FEATURES, PLAYER_WIDTH),
            nn.ReLU(),
            nn.Linear(PLAYER_WIDTH, PLAYER_WIDTH),
            nn.ReLU(),
        )
        self.teammate = PairScorer()
        self.opponent = PairScorer()
        self.attention = OpponentPairAttention() if attention else None
        pair_first, pair_second = torch.triu_indices(LINEUP_SIZE, LINEUP_SIZE, offset=1).unbind()
        self.register_buffer("pair_first", pair_first, persistent=False)
        self.register_buffer("pair_second", pair_second, persistent=False)

    def decompose(self, home: Tensor, away: Tensor) -> PairScores:
        """Return 10 teammate rates per side and the 5-by-5 opponent rates and weights."""
        if home.ndim != 3 or home.shape[1:] != (LINEUP_SIZE, PLAYER_FEATURES) or away.shape != home.shape:
            raise ValueError(f"home and away must have matching [batch, {LINEUP_SIZE}, {PLAYER_FEATURES}] shapes")

        joined = torch.cat((home, away), dim=0)
        return self._decompose_encoded(self.player_encoder(joined))

    def decompose_profiles(self, profiles: Tensor, home_index: Tensor, away_index: Tensor) -> PairScores:
        """Encode each profile used in the batch once, then score indexed lineups."""
        if profiles.ndim != 2 or profiles.shape[1] != PLAYER_FEATURES:
            raise ValueError(f"profiles must have shape [profiles, {PLAYER_FEATURES}]")
        if home_index.ndim != 2 or home_index.shape[1] != LINEUP_SIZE or away_index.shape != home_index.shape:
            raise ValueError(f"home_index and away_index must have matching [batch, {LINEUP_SIZE}] shapes")

        joined = torch.cat((home_index, away_index), dim=0)
        unique, lookup = torch.unique(joined, return_inverse=True)
        return self._decompose_encoded(self.player_encoder(profiles[unique]), lookup)

    def _decompose_encoded(self, encoded: Tensor, lookup: Tensor | None = None) -> PairScores:
        teammate_left = self.teammate.transform_left(encoded)
        opponent_left = self.opponent.transform_left(encoded)
        lineups = encoded
        if lookup is not None:
            lineups = encoded[lookup]
            teammate_left = teammate_left[lookup]
            opponent_left = opponent_left[lookup]

        home_encoded, away_encoded = lineups.tensor_split(2, dim=0)
        reversed_lineups = torch.cat((away_encoded, home_encoded), dim=0)

        teammate_projection = self.teammate.contract(teammate_left, lineups)
        teammate_forward = teammate_projection[:, self.pair_first, self.pair_second]
        teammate_reverse = teammate_projection[:, self.pair_second, self.pair_first]
        teammate_rates = 0.5 * (
            self.teammate.score(teammate_forward) + self.teammate.score(teammate_reverse)
        ).squeeze(-1)
        home_teammate_rates, away_teammate_rates = teammate_rates.tensor_split(2, dim=0)

        opponent_projection = self.opponent.contract(opponent_left, reversed_lineups)
        opponent_forward, opponent_reverse = self.opponent.score(opponent_projection).squeeze(-1).tensor_split(
            2, dim=0
        )
        opponent_rates = opponent_forward - opponent_reverse.transpose(-1, -2)
        if self.attention is None:
            opponent_weights = torch.full_like(opponent_rates, 1.0 / (LINEUP_SIZE**2))
        else:
            attention_logits = self.attention(opponent_projection, lineups, reversed_lineups)
            attention_forward, attention_reverse = attention_logits.tensor_split(2, dim=0)
            symmetric_logits = 0.5 * (attention_forward + attention_reverse.transpose(-1, -2))
            opponent_weights = symmetric_logits.flatten(start_dim=1).softmax(dim=-1).reshape_as(opponent_rates)

        return PairScores(home_teammate_rates, away_teammate_rates, opponent_rates, opponent_weights)

    def forward(
        self, home: Tensor, away: Tensor, minutes: Tensor | float, ridge_rate: Tensor | float
    ) -> Tensor:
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


def _point_margin(scores: PairScores, minutes: Tensor | float, ridge_rate: Tensor | float) -> Tensor:
    correction_rate = scores.correction_rate
    minutes = _batch_values(minutes, correction_rate, "minutes")
    ridge_rate = _batch_values(ridge_rate, correction_rate, "ridge_rate")
    return minutes * (ridge_rate + correction_rate)


def _batch_values(values: Tensor | float, reference: Tensor, name: str) -> Tensor:
    values = torch.as_tensor(values, dtype=reference.dtype, device=reference.device)
    if values.ndim == 0:
        return values.expand_as(reference)
    if values.shape == (reference.shape[0], 1):
        return values.squeeze(-1)
    if values.shape != reference.shape:
        raise ValueError(f"{name} must be scalar or have shape [batch] or [batch, 1]")
    return values


def duration_huber_loss(
    predicted_margin: Tensor,
    actual_margin: Tensor,
    minutes: Tensor | float,
    delta: float = 1.5,
    reduction: str = "mean",
) -> Tensor:
    """Apply Huber loss to point-margin error divided by sqrt(max(minutes, 1))."""
    if predicted_margin.ndim == 2 and predicted_margin.shape[1] == 1:
        predicted_margin = predicted_margin.squeeze(-1)
    if predicted_margin.ndim != 1:
        raise ValueError("predicted_margin must have shape [batch] or [batch, 1]")
    actual_margin = _batch_values(actual_margin, predicted_margin, "actual_margin")
    minutes = _batch_values(minutes, predicted_margin, "minutes")
    residual = (predicted_margin - actual_margin) / minutes.clamp_min(1.0).sqrt()
    return F.huber_loss(residual, torch.zeros_like(residual), delta=delta, reduction=reduction)
