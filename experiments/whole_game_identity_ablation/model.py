"""Matched whole-game identity variants for the actual co-play correction."""

import math

import torch
from torch import nn

from whole_game.models.win_model import WinModel


VARIANTS = ("baseline", "player_8d", "franchise", "franchise_season")
PLAYER_SCALAR = "player_scalar"
PLAYER_DIM = 8


class PlayerProjection(nn.Module):
    """Keep the original stat projection and add a separately scaled branch."""

    def __init__(self, stats, scale):
        super().__init__()
        self.stats = stats
        self.identity = nn.Linear(PLAYER_DIM, stats.out_features, bias=False)
        self.scale = scale

    def forward(self, combined):
        stats, identity = combined.split((self.stats.in_features, PLAYER_DIM), dim=-1)
        return self.stats(stats) + self.scale * self.identity(identity)


def zero_scalar_table(count):
    table = nn.Embedding(count + 1, 1, padding_idx=0)
    nn.init.zeros_(table.weight)
    return table


class IdentityCorrection(nn.Module):
    """Produce the correction to a frozen ridge win logit.

    IDs are contiguous training-vocabulary indices. Index zero represents
    padding and unseen identities. Each table is shared across teams/sides.
    """

    def __init__(self, model_config, variant, *, num_players=0, num_franchises=0,
                 num_team_seasons=0, player_scale=0.25, season_l2=0.02,
                 franchise_l2=0.002, player_l2=0.0001):
        super().__init__()
        if variant not in (*VARIANTS, PLAYER_SCALAR):
            raise ValueError(f"Unknown identity variant: {variant}")
        if (model_config["architecture"] != "attention" or model_config.get("objective", "bce") != "bce"
                or model_config["model_config"].get("prior_mode", "coplay") != "coplay"):
            raise ValueError("Identity experiments require the actual co-play BCE model")
        if any(not math.isfinite(value) or value < 0
               for value in (player_scale, season_l2, franchise_l2, player_l2)):
            raise ValueError("Identity scale and regularization must be finite and nonnegative")
        if ((variant in ("player_8d", PLAYER_SCALAR) and num_players < 1)
                or (variant in ("franchise", "franchise_season") and num_franchises < 1)
                or (variant == "franchise_season" and num_team_seasons < 1)):
            raise ValueError("Each enabled identity table needs a training vocabulary")

        self.model = WinModel(**model_config)
        self.config = dict(model_config=self.model.config, variant=variant, num_players=num_players,
                           num_franchises=num_franchises, num_team_seasons=num_team_seasons,
                           player_scale=player_scale, season_l2=season_l2,
                           franchise_l2=franchise_l2, player_l2=player_l2)
        self.player_embedding = None
        self.player_strength = None
        self.franchise_strength = None
        self.season_strength = None
        backbone = self.model.backbone
        with torch.no_grad():
            backbone.scorer[-1].weight.zero_()
            backbone.scorer[-1].bias.zero_()
            backbone.home_bias.zero_()

        # Preserve the common initialization and subsequent dropout RNG draws.
        with torch.random.fork_rng(devices=[]):
            if variant == "player_8d":
                self.player_embedding = nn.Embedding(num_players + 1, PLAYER_DIM, padding_idx=0)
                backbone.projection = PlayerProjection(backbone.projection, player_scale)
                backbone.config["feature_count"] += PLAYER_DIM
            if variant == PLAYER_SCALAR:
                self.player_strength = zero_scalar_table(num_players)
            if variant in ("franchise", "franchise_season"):
                self.franchise_strength = zero_scalar_table(num_franchises)
            if variant == "franchise_season":
                self.season_strength = zero_scalar_table(num_team_seasons)

    @staticmethod
    def _embed(table, ids, minutes):
        return table(ids.masked_fill(minutes <= 0, 0))

    def forward(self, home, away, home_weights, away_weights, home_coplay, away_coplay, cross_coplay,
                home_player_ids, away_player_ids, home_franchise, away_franchise,
                home_team_season, away_team_season, *, venue_sign=1.):
        if self.player_embedding is not None:
            home = torch.cat((home, self._embed(self.player_embedding, home_player_ids, home_weights)), dim=-1)
            away = torch.cat((away, self._embed(self.player_embedding, away_player_ids, away_weights)), dim=-1)
        score, _ = self.model(home, away, home_weights, away_weights, home_coplay, away_coplay, cross_coplay,
                              venue_sign=venue_sign)
        if self.player_strength is not None:
            home_value = self._embed(self.player_strength, home_player_ids, home_weights).squeeze(-1)
            away_value = self._embed(self.player_strength, away_player_ids, away_weights).squeeze(-1)
            score = (score + (home_value * home_weights).sum(dim=1) / home_weights.sum(dim=1)
                     - (away_value * away_weights).sum(dim=1) / away_weights.sum(dim=1))
        if self.franchise_strength is not None:
            score = score + (self.franchise_strength(home_franchise) - self.franchise_strength(away_franchise)).squeeze(-1)
        if self.season_strength is not None:
            score = score + (self.season_strength(home_team_season) - self.season_strength(away_team_season)).squeeze(-1)
        return score

    def regularization(self):
        penalty = self.model.backbone.home_bias.new_zeros(())
        for table, strength in ((self.player_embedding, self.config["player_l2"]),
                                (self.player_strength, self.config["player_l2"]),
                                (self.franchise_strength, self.config["franchise_l2"]),
                                (self.season_strength, self.config["season_l2"])):
            if table is not None:
                penalty = penalty + strength * table.weight[1:].square().mean()
        return penalty

    @torch.no_grad()
    def projected_identity_ratio(self, home, away, home_weights, away_weights, home_player_ids, away_player_ids):
        """Identity-to-stats norm ratio for each active slot with a known ID."""
        if self.player_embedding is None:
            raise ValueError("Projected identity ratio requires the player_8d variant")
        projection = self.model.backbone.projection
        ratios = []
        for stats, weights, ids in ((home, home_weights, home_player_ids), (away, away_weights, away_player_ids)):
            include = (weights > 0) & (ids > 0)
            stat_norm = projection.stats(stats[include]).norm(dim=-1)
            id_norm = projection.identity(self.player_embedding(ids[include])).norm(dim=-1) * projection.scale
            ratios.append(id_norm / stat_norm.clamp_min(1e-8))
        return torch.cat(ratios)
