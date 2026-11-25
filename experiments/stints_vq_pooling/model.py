"""Contextual pooling over a frozen dictionary of player-profile vectors."""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn

from experiments.stints_vector_quantized.model import QuantizedStintMLP


class PooledQuantizedStintMLP(QuantizedStintMLP):
    """Keep player identities fixed and learn a shared five-player pooling rule.

    The contextual score sees an individual prototype and its own lineup's mean.
    The same scorer processes every player, lineup, and home/away side. There is
    no NBA-team identity input. Both pooling modes instantiate the same parameters
    so callers can match complete initial state dictionaries across controls.
    """

    def __init__(self, feature_count=507, dropout=0., encoder_hidden_dim=64,
                 embedding_dim=32, head_hidden_dims=(64,32), num_prototypes=32,
                 commitment=.25, vq_weight=1., pooling="contextual", pool_hidden_dim=16):
        if pooling not in {"mean","contextual"}:
            raise ValueError("Require mean or contextual pooling")
        if (isinstance(pool_hidden_dim,bool) or not isinstance(pool_hidden_dim,Integral)
                or pool_hidden_dim < 1):
            raise ValueError("Require a positive pooling hidden width")
        super().__init__(feature_count=feature_count,dropout=dropout,
            encoder_hidden_dim=encoder_hidden_dim,embedding_dim=embedding_dim,
            head_hidden_dims=head_hidden_dims,num_prototypes=num_prototypes,
            commitment=commitment,vq_weight=vq_weight)
        self.config.update(pooling=pooling,pool_hidden_dim=int(pool_hidden_dim))
        self.pool_scorer = nn.Sequential(
            nn.Linear(2*embedding_dim,int(pool_hidden_dim)),nn.Tanh(),
            nn.Linear(int(pool_hidden_dim),1,bias=False))
        # Zero scores give exactly the same 1/5 weighting in both controls.
        nn.init.zeros_(self.pool_scorer[-1].weight)
        self.encoder.requires_grad_(False)
        self.codebook.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        self.codebook.eval()
        return self

    def pool_quantized(self,vectors):
        """Return a pooled vector and one normalized weight per player.

        ``vectors`` has shape (batch,5,embedding_dim). Equal prototype vectors
        receive equal per-player weights; repeated types retain multiplicity.
        """
        if (not isinstance(vectors,torch.Tensor) or vectors.ndim != 3
                or tuple(vectors.shape[1:]) != (5,self.config["embedding_dim"])
                or not vectors.is_floating_point() or not bool(torch.isfinite(vectors).all())):
            raise ValueError("Require five finite prototype vectors per lineup")
        mean = vectors.mean(dim=1)
        uniform = vectors.new_full(vectors.shape[:2],1/5)
        if self.config["pooling"] == "mean":
            return mean,uniform
        context = mean.unsqueeze(1).expand_as(vectors)
        scores = self.pool_scorer(torch.cat((vectors,context),dim=-1)).squeeze(-1)
        weights = torch.softmax(scores,dim=1)
        # This is mathematically sum_i weights_i*vectors_i. The residual form
        # reproduces torch.mean bit-for-bit at uniform initialization without
        # removing the gradient through the attention weights.
        pooled = mean+((weights-uniform).unsqueeze(-1)*vectors).sum(dim=1)
        return pooled,weights

    def forward_quantized(self,home_q,away_q,*,venue_sign=1.):
        """Score already-quantized lineups without executing the frozen encoder."""
        if (not isinstance(home_q,torch.Tensor) or not isinstance(away_q,torch.Tensor)
                or home_q.shape != away_q.shape):
            raise ValueError("Require aligned home/away prototype tensors")
        if venue_sign not in (-1,0,1):
            raise ValueError("venue_sign must be -1, 0, or 1")
        home,_ = self.pool_quantized(home_q)
        away,_ = self.pool_quantized(away_q)
        self._quantization_loss = home_q.new_zeros(())
        return (self.scorer(self._pair(home,away))-self.scorer(self._pair(away,home))).squeeze(-1)+self.home_bias*venue_sign

    def forward(self,home,away,*,venue_sign=1.):
        """Quantize raw player statistics using the unchanged frozen dictionary."""
        if (not isinstance(home,torch.Tensor) or not isinstance(away,torch.Tensor)
                or home.ndim != 3 or home.shape != away.shape
                or tuple(home.shape[1:]) != (5,self.config["feature_count"])):
            raise ValueError("Require matching five-player statistic tensors")
        with torch.no_grad():
            _,home_q = self.encode_assignments(home)
            _,away_q = self.encode_assignments(away)
        return self.forward_quantized(home_q,away_q,venue_sign=venue_sign)
