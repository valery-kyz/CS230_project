"""Blend team identity into the player projection before co-play attention."""

import math

import torch
from torch import nn

from experiments.whole_game_standalone_identity.model import StandaloneIdentity


TEAM_DIMENSIONS = {
    "team_gate_4d": 4,
    "team_gate_32d": 32,
    "team_append_32d": 32,
}
VARIANTS = ("baseline", *TEAM_DIMENSIONS)


class TeamProjection(nn.Module):
    """Apply a team gate or the team columns of a concatenated linear layer."""

    def __init__(self, stats, team_dim, gate_scale):
        super().__init__()
        self.stats = stats
        self.team = nn.Linear(team_dim, stats.out_features, bias=False)
        self.gate_scale = gate_scale

    def forward(self, combined):
        stats, team = combined.split((self.stats.in_features, self.team.in_features), dim=-1)
        projected_stats = self.stats(stats)
        projected_team = self.team(team)
        if self.gate_scale is None:
            return projected_stats + projected_team
        return projected_stats * (1.0 + self.gate_scale * projected_team.tanh())


class TeamBlend(StandaloneIdentity):
    """Standalone game logits with optional team context in each player token."""

    def __init__(self, model_config, variant, *, num_players=0, num_franchises=0,
                 num_team_seasons=0, train_home_win_rate=.5, gate_scale=.1,
                 season_l2=.02, franchise_l2=.002, player_scale=.25, player_l2=.0001):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown team blend variant: {variant}")
        if not math.isfinite(gate_scale) or not 0.0 < gate_scale < 1.0:
            raise ValueError("Gate scale must be finite and between zero and one")
        team_dim = TEAM_DIMENSIONS.get(variant)
        if team_dim is not None and min(num_franchises, num_team_seasons) < 1:
            raise ValueError("The team branch needs a training vocabulary")
        super().__init__(model_config, "baseline", num_players=num_players,
                         num_franchises=num_franchises, num_team_seasons=num_team_seasons,
                         train_home_win_rate=train_home_win_rate, player_scale=player_scale,
                         season_l2=season_l2, franchise_l2=franchise_l2, player_l2=player_l2)
        self.config.update(variant=variant, gate_scale=gate_scale)
        if team_dim is not None:
            # Start the team feature at zero and preserve the baseline dropout RNG.
            with torch.random.fork_rng(devices=[]):
                self.franchise_vector = nn.Embedding(num_franchises + 1, team_dim, padding_idx=0)
                self.season_vector = nn.Embedding(num_team_seasons + 1, team_dim, padding_idx=0)
                nn.init.zeros_(self.franchise_vector.weight)
                nn.init.zeros_(self.season_vector.weight)
                backbone = self.model.backbone
                scale = None if variant == "team_append_32d" else gate_scale
                backbone.projection = TeamProjection(backbone.projection, team_dim, scale)
                backbone.config["feature_count"] += team_dim

    def _with_team(self, players, franchise, season):
        team = self.franchise_vector(franchise) + self.season_vector(season)
        return torch.cat((players, team[:, None, :].expand(-1, players.shape[1], -1)), dim=-1)

    def forward(self, home, away, home_weights, away_weights, home_coplay, away_coplay,
                cross_coplay, home_player_ids, away_player_ids, home_franchise, away_franchise,
                home_team_season, away_team_season, *, venue_sign=1.):
        if self.franchise_vector is not None:
            home = self._with_team(home, home_franchise, home_team_season)
            away = self._with_team(away, away_franchise, away_team_season)
        logits, _ = self.model(home, away, home_weights, away_weights, home_coplay,
                               away_coplay, cross_coplay, venue_sign=venue_sign)
        return logits
