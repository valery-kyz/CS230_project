"""Matched identity ablations for the standalone whole-game co-play model."""

import math

import torch
from torch import nn

from experiments.whole_game_identity_ablation.model import PLAYER_DIM, PlayerProjection, zero_scalar_table
from whole_game.models.win_model import WinModel


VARIANTS = ("baseline", "player_8d", "franchise", "franchise_season", "team_4d_pool", "team_4d_query")
TEAM_DIM = 4


class StandaloneIdentity(nn.Module):
    """Standalone winner logit with optional train-only identity features."""

    def __init__(self, model_config, variant, *, num_players=0, num_franchises=0,
                 num_team_seasons=0, train_home_win_rate=.5, player_scale=.25, season_l2=.02,
                 franchise_l2=.002, player_l2=.0001):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown identity variant: {variant}")
        if (model_config["architecture"] != "attention" or model_config.get("objective", "bce") != "bce"
                or model_config["model_config"].get("prior_mode", "coplay") != "coplay"):
            raise ValueError("Require the standalone actual co-play BCE model")
        if not 0 < train_home_win_rate < 1 or any(
            not math.isfinite(value) or value < 0 for value in (player_scale, season_l2, franchise_l2, player_l2)
        ):
            raise ValueError("Require a valid training win rate and finite nonnegative identity settings")
        team_variant = variant in ("team_4d_pool", "team_4d_query")
        if ((variant == "player_8d" and num_players < 1)
                or (variant in ("franchise", "franchise_season") and num_franchises < 1)
                or (variant == "franchise_season" and num_team_seasons < 1)
                or (team_variant and min(num_franchises, num_team_seasons) < 1)):
            raise ValueError("Each enabled identity branch needs a training vocabulary")

        self.model = WinModel(**model_config)
        self.config = dict(model_config=self.model.config, variant=variant, num_players=num_players,
                           num_franchises=num_franchises, num_team_seasons=num_team_seasons,
                           train_home_win_rate=train_home_win_rate, player_scale=player_scale,
                           season_l2=season_l2, franchise_l2=franchise_l2, player_l2=player_l2)
        self.player_embedding = None
        self.franchise_strength = None
        self.season_strength = None
        self.franchise_vector = None
        self.season_vector = None
        self.pool_projection = None
        self.teammate_query = None
        self.opponent_query = None
        backbone = self.model.backbone
        with torch.no_grad():
            backbone.home_bias.fill_(math.log(train_home_win_rate / (1 - train_home_win_rate)))

        # Match the backbone initialization and subsequent dropout RNG across arms.
        with torch.random.fork_rng(devices=[]):
            if variant == "player_8d":
                self.player_embedding = nn.Embedding(num_players + 1, PLAYER_DIM, padding_idx=0)
                backbone.projection = PlayerProjection(backbone.projection, player_scale)
                backbone.config["feature_count"] += PLAYER_DIM
            if variant in ("franchise", "franchise_season"):
                self.franchise_strength = zero_scalar_table(num_franchises)
            if variant == "franchise_season":
                self.season_strength = zero_scalar_table(num_team_seasons)
            if team_variant:
                self.franchise_vector = nn.Embedding(num_franchises + 1, TEAM_DIM, padding_idx=0)
                self.season_vector = nn.Embedding(num_team_seasons + 1, TEAM_DIM, padding_idx=0)
                nn.init.zeros_(self.franchise_vector.weight)
                nn.init.zeros_(self.season_vector.weight)
            if variant == "team_4d_pool":
                self.pool_projection = nn.Linear(4 * TEAM_DIM, backbone.scorer[0].out_features, bias=False)
            if variant == "team_4d_query":
                width = backbone.config["embedding_dim"]
                self.teammate_query = nn.Linear(TEAM_DIM, width, bias=False)
                self.opponent_query = nn.Linear(TEAM_DIM, width, bias=False)

    @staticmethod
    def _query_attention(block, query, context, team_query, prior, query_active, context_active):
        """Shift the query passed to MHA; leave keys, values, and residual alone."""
        query = torch.where(query_active[:, :, None], query, torch.zeros_like(query))
        context = torch.where(context_active[:, :, None], context, torch.zeros_like(context))
        adjustment = team_query[:, None, :] * query_active[:, :, None]
        attended, _ = block.attention(query + adjustment, context, context,
                                     attn_mask=block.prior_mask(prior, query_active, context_active),
                                     need_weights=False)
        result = block.attention_norm(query + block.attention_dropout(attended))
        result = block.ffn_norm(result + block.ffn(result))
        return torch.where(query_active[:, :, None], result, torch.zeros_like(result))

    def _query_teams(self, home, away, hw, aw, hh, aa, ha, home_team, away_team):
        backbone = self.model.backbone
        backbone._validate(home, away, hw, aw)
        home_active, away_active = backbone._validate_coplay(home, hw, aw, hh, aa, ha)
        home = backbone.projection(torch.where(home_active[:, :, None], home, torch.zeros_like(home)))
        away = backbone.projection(torch.where(away_active[:, :, None], away, torch.zeros_like(away)))
        team_block, cross_block = backbone.teammate_attention, backbone.opponent_attention
        home = self._query_attention(team_block, home, home, self.teammate_query(home_team),
                                     hh, home_active, home_active)
        away = self._query_attention(team_block, away, away, self.teammate_query(away_team),
                                     aa, away_active, away_active)
        home, away = (
            self._query_attention(cross_block, home, away, self.opponent_query(home_team),
                                  ha, home_active, away_active),
            self._query_attention(cross_block, away, home, self.opponent_query(away_team),
                                  ha.transpose(1, 2), away_active, home_active),
        )
        hw = hw / hw.sum(dim=1, keepdim=True)
        aw = aw / aw.sum(dim=1, keepdim=True)
        return (home * hw[:, :, None]).sum(1), (away * aw[:, :, None]).sum(1)

    def _team_score(self, home, away, home_team, away_team):
        backbone = self.model.backbone
        score_input = backbone._pair_features(home, away)
        if self.pool_projection is None:
            return backbone.scorer(score_input)
        team_input = backbone._pair_features(home_team, away_team)
        result = backbone.scorer[0](score_input) + self.pool_projection(team_input)
        for layer in list(backbone.scorer)[1:]:
            result = layer(result)
        return result

    def forward(self, home, away, home_weights, away_weights, home_coplay, away_coplay, cross_coplay,
                home_player_ids, away_player_ids, home_franchise, away_franchise,
                home_team_season, away_team_season, *, venue_sign=1.):
        if self.player_embedding is not None:
            home_ids = home_player_ids.masked_fill(home_weights <= 0, 0)
            away_ids = away_player_ids.masked_fill(away_weights <= 0, 0)
            home = torch.cat((home, self.player_embedding(home_ids)), dim=-1)
            away = torch.cat((away, self.player_embedding(away_ids)), dim=-1)
        inputs = (home, away, home_weights, away_weights, home_coplay, away_coplay, cross_coplay)
        if self.franchise_vector is None:
            score, _ = self.model(*inputs, venue_sign=venue_sign)
        else:
            backbone = self.model.backbone
            backbone._venue_sign(venue_sign)
            home_team = self.franchise_vector(home_franchise) + self.season_vector(home_team_season)
            away_team = self.franchise_vector(away_franchise) + self.season_vector(away_team_season)
            if self.teammate_query is None:
                home, away = backbone.extract_teams(*inputs)
            else:
                home, away = self._query_teams(*inputs, home_team, away_team)
            score = (self._team_score(home, away, home_team, away_team)
                     - self._team_score(away, home, away_team, home_team)).squeeze(-1)
            score = score + backbone.home_bias * venue_sign
        if self.franchise_strength is not None:
            score = score + (self.franchise_strength(home_franchise) - self.franchise_strength(away_franchise)).squeeze(-1)
        if self.season_strength is not None:
            score = score + (self.season_strength(home_team_season) - self.season_strength(away_team_season)).squeeze(-1)
        return score

    def regularization(self):
        penalty = self.model.backbone.home_bias.new_zeros(())
        for table, scale in ((self.player_embedding, self.config["player_l2"]),
                             (self.franchise_strength, self.config["franchise_l2"]),
                             (self.season_strength, self.config["season_l2"]),
                             (self.franchise_vector, self.config["franchise_l2"]),
                             (self.season_vector, self.config["season_l2"])):
            if table is not None:
                penalty = penalty + scale * table.weight[1:].square().mean()
        return penalty

    @torch.no_grad()
    def projected_identity_ratio(self, home, away, home_weights, away_weights, home_player_ids, away_player_ids):
        """Identity-to-stats norm ratio for active slots with a known player ID."""
        if self.player_embedding is None:
            raise ValueError("Projected identity ratio requires the player_8d variant")
        projection = self.model.backbone.projection
        ratios = []
        for stats, weights, ids in ((home, home_weights, home_player_ids), (away, away_weights, away_player_ids)):
            known = (weights > 0) & (ids > 0)
            stat_norm = projection.stats(stats[known]).norm(dim=-1)
            id_norm = projection.identity(self.player_embedding(ids[known])).norm(dim=-1) * projection.scale
            ratios.append(id_norm / stat_norm.clamp_min(1e-8))
        return torch.cat(ratios)
