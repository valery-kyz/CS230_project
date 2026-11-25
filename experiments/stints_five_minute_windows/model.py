"""Comparable Keras predictors for five-minute, window-start forecasts.

Only the two starting lineups and optional starting score/clock enter these
models. Future substitutions, minutes, and observed co-play are never inputs.
The original attention arm reuses the existing stint factory unchanged.
"""
import math
from numbers import Integral, Real

import keras

from experiments.stints_attention_regression.cross_attention import CrossAttention
from experiments.stints_attention_regression.home_advantage import HomeAdvantage
from experiments.stints_attention_regression.model import build_model as build_stint_model
from experiments.stints_attention_regression.player_encoder import PlayerEncoder
from experiments.stints_attention_regression.player_readout import PlayerReadout
from experiments.stints_attention_regression.self_attention import SelfAttention
from experiments.stints_attention_regression.starting_context import StartingContext

from .linear_encoder import LinearEncoder
from .residual_readout import GatedResidual


VARIANTS = ("linear", "attention", "linear_encoder", "attention_residual")
DESCRIPTIONS = {
    "linear": "Shared linear player scores with starting score/clock correction",
    "attention": "Original stint MLP encoder, self-attention and cross-attention",
    "linear_encoder": "Single linear player projection, self-attention and cross-attention",
    "attention_residual": "Linear player scores plus a zero-gated attention correction",
}


def _validate(variant, feature_count, encoder_hidden_dim, embedding_dim,
              attention_heads, ffn_hidden_dim, dropout, home_advantage_init,
              use_context):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; choose from {VARIANTS}")
    dimensions = (feature_count, encoder_hidden_dim, embedding_dim,
                  attention_heads, ffn_hidden_dim)
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
           for value in dimensions):
        raise ValueError("Feature count, layer widths, and head count must be positive integers")
    if embedding_dim % attention_heads:
        raise ValueError("embedding_dim must be divisible by attention_heads")
    if (isinstance(dropout, bool) or not isinstance(dropout, Real)
            or not math.isfinite(dropout) or not 0 <= dropout < 1):
        raise ValueError("dropout must be finite and in [0, 1)")
    if (isinstance(home_advantage_init, bool) or not isinstance(home_advantage_init, Real)
            or not math.isfinite(home_advantage_init)):
        raise ValueError("home_advantage_init must be finite")
    if not isinstance(use_context, bool):
        raise ValueError("use_context must be a boolean")


def _attention_difference(home, away, *, encoder, embedding_dim,
                          attention_heads, ffn_hidden_dim, dropout):
    config = dict(embedding_dim=int(embedding_dim), attention_heads=int(attention_heads),
                  ffn_hidden_dim=int(ffn_hidden_dim), dropout=float(dropout))
    teammate_attention = SelfAttention(**config, name="self_attention")
    opponent_attention = CrossAttention(**config, name="cross_attention")
    home_encoded, away_encoded = encoder(home), encoder(away)
    home_team = teammate_attention(home_encoded)
    away_team = teammate_attention(away_encoded)
    # Both directions use the same pre-cross states.
    home_opponents = opponent_attention([home_team, away_team])
    away_opponents = opponent_attention([away_team, home_team])
    return PlayerReadout(name="player_readout")([home_opponents, away_opponents])


def build_model(variant="attention", feature_count=452, encoder_hidden_dim=64,
                embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                dropout=0.1, home_advantage_init=0.0, use_context=True):
    """Build a predictor of home-minus-away points over the next five minutes.

    Inputs are dictionaries with home/away shapes (batch, 5, feature_count).
    With use_context=True, context is (batch, 2):
    [starting home score margin / 20, elapsed game minutes / 48].

    Every player/team shares the same scorer and interaction blocks. Swapping
    teams and negating the context margin negates the non-venue contribution.
    The separately learned home advantage remains fixed.

    The linear arm has linear player scores and the same StartingContext layer
    as the attention arms. That layer also permits a score-clock term and an
    elapsed-time modulation of the signed lineup score.
    """
    _validate(variant, feature_count, encoder_hidden_dim, embedding_dim,
              attention_heads, ffn_hidden_dim, dropout, home_advantage_init,
              use_context)
    config = dict(feature_count=int(feature_count), encoder_hidden_dim=int(encoder_hidden_dim),
                  embedding_dim=int(embedding_dim), attention_heads=int(attention_heads),
                  ffn_hidden_dim=int(ffn_hidden_dim), dropout=float(dropout),
                  home_advantage_init=float(home_advantage_init), use_context=use_context)
    if variant == "attention":
        return build_stint_model(**config)

    home = keras.Input(shape=(5, int(feature_count)), name="home", dtype="float32")
    away = keras.Input(shape=(5, int(feature_count)), name="away", dtype="float32")
    inputs = {"home": home, "away": away}

    if variant in {"linear", "attention_residual"}:
        difference = PlayerReadout(name="linear_readout")([home, away])
    if variant in {"linear_encoder", "attention_residual"}:
        encoder = (LinearEncoder(int(embedding_dim), name="player_encoder")
                   if variant == "linear_encoder"
                   else PlayerEncoder(int(encoder_hidden_dim), int(embedding_dim), name="player_encoder"))
        attention = _attention_difference(home, away, encoder=encoder,
            embedding_dim=embedding_dim, attention_heads=attention_heads,
            ffn_hidden_dim=ffn_hidden_dim, dropout=dropout)
        difference = (attention if variant == "linear_encoder" else
                      GatedResidual(name="attention_residual")([difference, attention]))

    if use_context:
        context = keras.Input(shape=(2,), name="context", dtype="float32")
        inputs["context"] = context
        difference = StartingContext(name="starting_context")([difference, context])
    prediction = HomeAdvantage(float(home_advantage_init), name="home_advantage")(difference)
    return keras.Model(inputs=inputs, outputs=prediction, name=f"five_minute_{variant}")


def load_model(path):
    """Load an experiment model after registering its shared custom layers."""
    return keras.models.load_model(path, compile=False)
