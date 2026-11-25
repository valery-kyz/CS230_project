"""Declarative Keras construction of the stint point-difference predictor."""
import math
from numbers import Integral, Real

import keras

from .cross_attention import CrossAttention
from .home_advantage import HomeAdvantage
from .player_encoder import PlayerEncoder
from .player_readout import PlayerReadout
from .self_attention import SelfAttention
from .starting_context import StartingContext


def build_model(feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
                attention_heads=4, ffn_hidden_dim=64, dropout=0.1,
                home_advantage_init=0.0, use_context=False):
    """Return a model accepting home/away (batch, 5, features).

    Both lineups share every component. Swapping them negates the learned
    lineup contribution while preserving the home advantage scalar. The
    optional context input is (batch, 2): starting score margin and clock.
    """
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

    home = keras.Input(shape=(5, int(feature_count)), name="home", dtype="float32")
    away = keras.Input(shape=(5, int(feature_count)), name="away", dtype="float32")

    encoder = PlayerEncoder(int(encoder_hidden_dim), int(embedding_dim), name="player_encoder")
    attention_config = dict(embedding_dim=int(embedding_dim),
                            attention_heads=int(attention_heads),
                            ffn_hidden_dim=int(ffn_hidden_dim), dropout=float(dropout))
    teammate_attention = SelfAttention(**attention_config, name="self_attention")
    opponent_attention = CrossAttention(**attention_config, name="cross_attention")

    home_encoded, away_encoded = encoder(home), encoder(away)
    home_teammates = teammate_attention(home_encoded)
    away_teammates = teammate_attention(away_encoded)
    # Both directions read the same pre-cross states, avoiding an order dependency.
    home_opponents = opponent_attention([home_teammates, away_teammates])
    away_opponents = opponent_attention([away_teammates, home_teammates])

    lineup_difference = PlayerReadout(name="player_readout")([home_opponents, away_opponents])
    inputs = {"home": home, "away": away}
    if use_context:
        context = keras.Input(shape=(2,), name="context", dtype="float32")
        inputs["context"] = context
        lineup_difference = StartingContext(name="starting_context")([lineup_difference, context])
    prediction = HomeAdvantage(float(home_advantage_init), name="home_advantage")(lineup_difference)
    return keras.Model(inputs=inputs, outputs=prediction, name="stints_attention_regression")
