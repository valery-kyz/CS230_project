"""Team-specific type preferences and composition interactions for stint pooling."""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from experiments.stints_vector_quantized.model import QuantizedStintMLP


class TeamTypePoolingMLP(QuantizedStintMLP):
    """Pool frozen prototype vectors using direct, trainable type scores.

    For lineup type fractions c, score_i = B[team,type_i] + A[type_i] @ c.
    ``composition`` omits B; ``mean`` ignores both tables. Every variant creates
    identical tables so the controls can share complete initial weights.
    Team index zero is an unknown identity with exactly zero team-specific effect.
    """

    def __init__(self, feature_count=507, dropout=0., encoder_hidden_dim=64,
                 embedding_dim=32, head_hidden_dims=(64,32), num_prototypes=32,
                 commitment=.25, vq_weight=1., num_teams=31,
                 pooling="team_composition"):
        if pooling not in {"mean","composition","team_composition"}:
            raise ValueError("Require mean, composition, or team_composition pooling")
        if isinstance(num_teams,bool) or not isinstance(num_teams,Integral) or num_teams < 1:
            raise ValueError("Require a positive team-table size including unknown index zero")
        super().__init__(feature_count=feature_count,dropout=dropout,
            encoder_hidden_dim=encoder_hidden_dim,embedding_dim=embedding_dim,
            head_hidden_dims=head_hidden_dims,num_prototypes=num_prototypes,
            commitment=commitment,vq_weight=vq_weight)
        self.config.update(num_teams=int(num_teams),pooling=pooling)
        self.type_interactions = nn.Parameter(torch.zeros(int(num_prototypes),int(num_prototypes)))
        self.team_type_bias = nn.Embedding(int(num_teams),int(num_prototypes),padding_idx=0)
        nn.init.zeros_(self.team_type_bias.weight)
        self.encoder.requires_grad_(False)
        self.codebook.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        self.codebook.eval()
        return self

    @staticmethod
    def _integer_tensor(value):
        return isinstance(value,torch.Tensor) and value.dtype in {
            torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64}

    def _lineup_types(self,type_ids):
        if (not self._integer_tensor(type_ids) or type_ids.ndim != 2
                or type_ids.shape[1] != 5 or not len(type_ids)
                or bool((type_ids<0).any()) or bool((type_ids>=self.config["num_prototypes"]).any())):
            raise ValueError("Require five integer player-type IDs in the codebook range per lineup")
        if type_ids.device != self.codebook.weight.device:
            raise ValueError("Player types and model must be on the same device")
        return type_ids.to(dtype=torch.long)

    def _team_ids(self,team_ids,batch_size,device):
        if team_ids is None:
            return torch.zeros(batch_size,dtype=torch.long,device=device)
        if not self._integer_tensor(team_ids):
            raise ValueError("Require integer team indices")
        if team_ids.ndim == 2 and tuple(team_ids.shape) == (batch_size,1):
            team_ids = team_ids.squeeze(1)
        if (team_ids.shape != (batch_size,) or team_ids.device != device
                or bool((team_ids<0).any()) or bool((team_ids>=self.config["num_teams"]).any())):
            raise ValueError("Require one valid team index per lineup, on the model device")
        return team_ids.to(dtype=torch.long)

    def pool_types(self,type_ids,team_ids=None):
        """Return one pooled vector and five normalized per-player weights.

        Players are an unordered multiset: repeated types get equal weights but
        remain separate appearances. No encoder, quantizer fit or update occurs.
        """
        types = self._lineup_types(type_ids)
        teams = self._team_ids(team_ids,len(types),types.device)
        vectors = self.codebook(types)
        mean = vectors.mean(dim=1)
        uniform = vectors.new_full(types.shape,1/5)
        if self.config["pooling"] == "mean":
            return mean,uniform
        composition = F.one_hot(types,num_classes=self.config["num_prototypes"]).to(vectors.dtype).mean(dim=1)
        all_scores = composition @ self.type_interactions.T
        if self.config["pooling"] == "team_composition":
            team_scores = self.team_type_bias(teams)
            # Mask after lookup as well as padding_idx=0: even a checkpoint with
            # a nonzero unknown row must not introduce an unknown-team effect.
            all_scores = all_scores+team_scores*(teams!=0).to(vectors.dtype).unsqueeze(-1)
        scores = all_scores.gather(1,types)
        weights = torch.softmax(scores,dim=1)
        # Algebraically sum_i weights_i*vectors_i. The residual form reproduces
        # torch.mean exactly when A and B give uniform weights, preserving direct
        # outcome gradients into both tables at their all-zero initialization.
        pooled = mean+((weights-uniform).unsqueeze(-1)*vectors).sum(dim=1)
        return pooled,weights

    def forward_types(self,home_types,away_types,home_team_ids=None,away_team_ids=None,*,venue_sign=1.):
        """Score lineups already assigned to the frozen player-type codebook."""
        if (not isinstance(home_types,torch.Tensor) or not isinstance(away_types,torch.Tensor)
                or home_types.shape != away_types.shape):
            raise ValueError("Require aligned home and away five-player type tensors")
        if venue_sign not in (-1,0,1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        home,_ = self.pool_types(home_types,home_team_ids)
        away,_ = self.pool_types(away_types,away_team_ids)
        self._quantization_loss = home.new_zeros(())
        return (self.scorer(self._pair(home,away))-self.scorer(self._pair(away,home))).squeeze(-1)+self.home_bias*venue_sign

    def forward(self,home,away,home_team_ids=None,away_team_ids=None,*,venue_sign=1.):
        """Map raw fixed statistics to unchanged types before team-aware pooling."""
        if (not isinstance(home,torch.Tensor) or not isinstance(away,torch.Tensor)
                or home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5,self.config["feature_count"])):
            raise ValueError("Require matching five-player statistic tensors")
        with torch.no_grad():
            home_types,_ = self.encode_assignments(home)
            away_types,_ = self.encode_assignments(away)
        return self.forward_types(home_types,away_types,home_team_ids,away_team_ids,venue_sign=venue_sign)
