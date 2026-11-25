"""Additive controls and the unchanged interaction MLP for curated inputs."""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn

from experiments.stints_unfiltered_bce.network import StintMLP


class LinearAdditive(nn.Module):
    """One shared linear player score, averaged within each five-player team."""

    def __init__(self, feature_count):
        super().__init__()
        if isinstance(feature_count,bool) or not isinstance(feature_count,Integral) or feature_count<1:
            raise ValueError("Require a positive feature width")
        self.config = dict(feature_count=int(feature_count))
        self.scorer = nn.Linear(int(feature_count),1,bias=False)
        nn.init.zeros_(self.scorer.weight)
        self.home_bias = nn.Parameter(torch.zeros(()))

    def forward(self, home, away, *, venue_sign=1.):
        _validate(home,away,self.config["feature_count"],venue_sign)
        return self.scorer(home.mean(1)-away.mean(1)).squeeze(-1)+self.home_bias*venue_sign


class NonlinearAdditive(nn.Module):
    """Nonlinear individual player scores with no teammate/opponent interaction."""

    def __init__(self, feature_count, dropout=0., encoder_hidden_dim=64, embedding_dim=32):
        super().__init__()
        if dropout!=0:
            raise ValueError("The matched additive control uses dropout zero")
        widths=(feature_count,encoder_hidden_dim,embedding_dim)
        if any(isinstance(v,bool) or not isinstance(v,Integral) or v<1 for v in widths):
            raise ValueError("Require positive feature and encoder widths")
        self.config=dict(feature_count=int(feature_count),dropout=float(dropout),
            encoder_hidden_dim=int(encoder_hidden_dim),embedding_dim=int(embedding_dim))
        self.encoder=nn.Sequential(nn.Linear(feature_count,encoder_hidden_dim),nn.ReLU(),
                                   nn.Linear(encoder_hidden_dim,embedding_dim),nn.ReLU())
        self.scorer=nn.Linear(embedding_dim,1,bias=False)
        self.home_bias=nn.Parameter(torch.zeros(()))

    def forward(self, home, away, *, venue_sign=1.):
        _validate(home,away,self.config["feature_count"],venue_sign)
        home_score=self.scorer(self.encoder(home)).squeeze(-1).mean(1)
        away_score=self.scorer(self.encoder(away)).squeeze(-1).mean(1)
        return home_score-away_score+self.home_bias*venue_sign


def _validate(home,away,width,venue_sign):
    if (home.ndim!=3 or home.shape!=away.shape or tuple(home.shape[1:])!=(5,width)
            or venue_sign not in (-1,0,1)):
        raise ValueError("Require aligned five-player inputs and a valid venue sign")


def model_class(family):
    if family=="linear_additive":return LinearAdditive
    if family=="nonlinear_additive":return NonlinearAdditive
    if family=="interaction_mlp":return StintMLP
    raise ValueError("Unknown curated-feature model family")
