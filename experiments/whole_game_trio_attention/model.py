"""Sparse attention over the teammate pairs each player shared the floor with."""

from __future__ import annotations

from math import sqrt
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PLAYER_WIDTH = 32
TRIO_WIDTH = 16


class TrioCorrection(nn.Module):
    """Return a signed game-logit correction from supported teammate trios."""

    def __init__(self, time_prior: bool, attention_dropout: float = 0.0) -> None:
        super().__init__()
        if (
            isinstance(attention_dropout, bool)
            or not isinstance(attention_dropout, Real)
            or not 0 <= attention_dropout < 1
        ):
            raise ValueError("Attention dropout must be a finite probability in [0, 1)")
        self.time_prior = time_prior
        self.attention_dropout = float(attention_dropout)
        self.pair_encoder = nn.Sequential(
            nn.Linear(3 * PLAYER_WIDTH, 32),
            nn.GELU(),
            nn.Linear(32, TRIO_WIDTH),
            nn.GELU(),
        )
        self.query = nn.Linear(PLAYER_WIDTH, TRIO_WIDTH)
        self.key = nn.Linear(TRIO_WIDTH, TRIO_WIDTH)
        self.value = nn.Linear(TRIO_WIDTH, TRIO_WIDTH)
        self.scorer = nn.Sequential(
            nn.Linear(TRIO_WIDTH, 16),
            nn.GELU(),
            nn.Linear(16, 1, bias=False),
        )
        nn.init.zeros_(self.scorer[-1].weight)

    def _messages(self, players: Tensor, weights: Tensor, triples: Tensor, seconds: Tensor) -> Tensor:
        teams, roster_size = players.shape[:2]
        team_ids, trio_ids = (seconds > 0).nonzero(as_tuple=True)
        slots = triples[team_ids, trio_ids]
        if bool(((slots < 0) | (slots >= roster_size) | (slots == slots.roll(1, dims=1))).any()):
            raise ValueError("Positive-duration trios require three distinct in-range player slots")
        active = (weights[team_ids[:, None], slots] > 0).all(dim=1)
        team_ids, trio_ids, slots = team_ids[active], trio_ids[active], slots[active]
        observed = players[team_ids[:, None], slots]

        # For each anchor, the two cyclic neighbors form an unordered pair.
        first, second = observed.roll(-1, dims=1), observed.roll(-2, dims=1)
        pair_features = torch.cat(((first + second) * 0.5, (first - second).abs(), first * second), dim=-1)
        pair = self.pair_encoder(pair_features)
        queries, keys, values = self.query(observed), self.key(pair), self.value(pair)
        logits = (queries * keys).sum(dim=-1) / sqrt(TRIO_WIDTH)
        if self.time_prior:
            logits = logits + seconds[team_ids, trio_ids, None].to(logits.dtype).log()

        anchors = (team_ids[:, None] * roster_size + slots).reshape(-1)
        logits = logits.reshape(-1)
        player_count = teams * roster_size
        maxima = logits.new_full((player_count,), float("-inf"))
        maxima.scatter_reduce_(0, anchors, logits.detach(), reduce="amax")
        exponentials = (logits - maxima[anchors]).exp()
        normalizers = logits.new_zeros((player_count,)).index_add_(0, anchors, exponentials)
        attention = exponentials / normalizers[anchors]
        attention = F.dropout(attention, p=self.attention_dropout, training=self.training)
        messages = values.new_zeros((player_count, TRIO_WIDTH)).index_add_(
            0, anchors, values.reshape(-1, TRIO_WIDTH) * attention[:, None],
        )
        return messages.reshape(teams, roster_size, TRIO_WIDTH)

    def forward(self, projected: Tensor, weights: Tensor, triples: Tensor, seconds: Tensor) -> Tensor:
        if projected.ndim != 4 or projected.shape[1] != 2 or projected.shape[-1] != PLAYER_WIDTH:
            raise ValueError("Projected players must have shape [batch, 2, players, 32]")
        if (
            weights.shape != projected.shape[:3]
            or triples.ndim != 4
            or triples.shape[:2] != projected.shape[:2]
            or triples.shape[-1] != 3
            or seconds.shape != triples.shape[:3]
        ):
            raise ValueError("Player weights, trio slots, and trio seconds must align")
        if triples.dtype != torch.long:
            raise ValueError("Trio slots must use torch.long indices")
        if not projected.is_floating_point() or not weights.is_floating_point():
            raise ValueError("Projected players and minute weights must be floating point")
        if any(value.device != projected.device for value in (weights, triples, seconds)):
            raise ValueError("Trio inputs must share a device")
        if not bool((torch.isfinite(weights) & weights.ge(0)).all() & (torch.isfinite(seconds) & seconds.ge(0)).all()):
            raise ValueError("Minute weights and trio seconds must be finite and nonnegative")

        games, _, roster_size, _ = projected.shape
        trio_count = triples.shape[-2]
        minutes = weights.reshape(games * 2, roster_size).to(projected.dtype)
        messages = self._messages(
            projected.reshape(games * 2, roster_size, PLAYER_WIDTH),
            minutes,
            triples.reshape(games * 2, trio_count, 3),
            seconds.reshape(games * 2, trio_count),
        )
        # Unsupported anchors retain their minute share and contribute zero.
        totals = minutes.sum(dim=-1, keepdim=True)
        shares = minutes / totals.clamp_min(torch.finfo(minutes.dtype).tiny)
        pooled = (messages * shares.unsqueeze(-1)).sum(dim=1)
        scores = self.scorer(pooled).reshape(games, 2)
        return scores[:, 0] - scores[:, 1]
