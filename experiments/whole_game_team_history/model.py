"""Co-play attention with a shared encoder for prior home and away games."""

import math

import torch
from torch import nn

from whole_game.models.coplay import CoplayWholeGameModel


VARIANTS = ("baseline", "weighted_history", "gru_history")


class PregameAttention(nn.Module):
    """Predict a correction to a fixed pregame ridge win logit."""

    def __init__(self, variant, player_features, history_features, *, history_width=16, half_life=4.):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unexpected model variant: {variant}")
        self.config = dict(variant=variant, player_features=player_features, history_features=history_features,
                           history_width=history_width, half_life=half_life)
        self.backbone = CoplayWholeGameModel(player_features, dropout=.25)
        self.history_encoder = self.history_projection = None
        nn.init.zeros_(self.backbone.scorer[-1].weight)
        nn.init.zeros_(self.backbone.scorer[-1].bias)
        with torch.random.fork_rng(devices=[]):
            if variant == "weighted_history":
                self.history_encoder = nn.Sequential(nn.Linear(history_features, history_width), nn.Tanh())
            elif variant == "gru_history":
                self.history_encoder = nn.GRU(history_features, history_width, batch_first=True)
            if self.history_encoder is not None:
                self.history_projection = nn.Linear(4 * history_width, self.backbone.scorer[0].out_features,
                                                    bias=False)

    def encode_history(self, history, mask):
        batch, teams, length, width = history.shape
        games = history.reshape(batch * teams, length, width)
        active = mask.reshape(batch * teams, length)
        count = active.sum(dim=1)
        if self.config["variant"] == "weighted_history":
            age = (count[:, None] - 1 - torch.arange(length, device=games.device)).clamp_min(0)
            weights = torch.exp(-math.log(2) * age / self.config["half_life"]) * active
            average = (games * weights[:, :, None]).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            context = self.history_encoder(average)
        else:
            sequence, _ = self.history_encoder(games)
            context = sequence[torch.arange(len(games), device=games.device), (count - 1).clamp_min(0)]
        result = torch.where((count > 0)[:, None], context, torch.zeros_like(context))
        return result.reshape(batch, teams, -1).unbind(dim=1)

    def score(self, home, away, home_context, away_context):
        pairs = self.backbone._pair_features(home, away)
        if self.history_projection is None:
            return self.backbone.scorer(pairs)
        context = self.backbone._pair_features(home_context, away_context)
        value = self.backbone.scorer[0](pairs) + self.history_projection(context)
        for layer in list(self.backbone.scorer)[1:]:
            value = layer(value)
        return value

    def forward(self, home, away, home_weights, away_weights, home_coplay, away_coplay, cross_coplay,
                history, history_mask, *, venue_sign=1.):
        self.backbone._venue_sign(venue_sign)
        home, away = self.backbone.extract_teams(home, away, home_weights, away_weights, home_coplay,
                                                away_coplay, cross_coplay)
        home_context, away_context = (None, None) if self.history_encoder is None else self.encode_history(
            history, history_mask)
        correction = (self.score(home, away, home_context, away_context)
                      - self.score(away, home, away_context, home_context)).squeeze(-1)
        return correction + self.backbone.home_bias * venue_sign
