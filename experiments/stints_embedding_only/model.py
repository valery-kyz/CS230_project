"""Shared learnable player identities without retrospective player statistics."""
from __future__ import annotations

import math
from numbers import Integral, Real

import keras

from experiments.stints_model_improvements.model import CheckedContext
from experiments.stints_outcome_labels.model import DurationContext
from experiments.stints_shared_mlp.model import UnknownEmbeddingMask


def build_model(num_players, use_context=False, player_embedding_dim=8,
                encoder_hidden_dim=64, pooled_dim=32, scorer_hidden_dim=32,
                embedding_l2=1e-6, context_dim=6):
    """Predict a duration-conditioned home outcome score from player IDs only.

    ``num_players`` includes the reserved unknown-player row at index zero.
    A single identity table and player encoder process both lineups, with
    permutation-invariant mean pooling within each team. Optional context
    contains only metadata available at the start of the stint.
    """
    dimensions = dict(num_players=num_players, player_embedding_dim=player_embedding_dim,
                      encoder_hidden_dim=encoder_hidden_dim, pooled_dim=pooled_dim,
                      scorer_hidden_dim=scorer_hidden_dim, context_dim=context_dim)
    for name, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(use_context, bool):
        raise ValueError("use_context must be a boolean")
    if (isinstance(embedding_l2, bool) or not isinstance(embedding_l2, Real)
            or not math.isfinite(embedding_l2) or embedding_l2 < 0):
        raise ValueError("embedding_l2 must be finite and nonnegative")
    num_players, player_embedding_dim, encoder_hidden_dim, pooled_dim, scorer_hidden_dim, context_dim = (
        int(dimensions[name]) for name in dimensions)
    inputs = dict(home_ids=keras.Input((5,), dtype="int32", name="home_ids"),
                  away_ids=keras.Input((5,), dtype="int32", name="away_ids"),
                  minutes=keras.Input((1,), dtype="float32", name="minutes"))
    embedding = keras.layers.Embedding(
        num_players, player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(float(embedding_l2)),
        name="player_embeddings")
    mask = UnknownEmbeddingMask(name="unknown_embedding_mask")
    encoder = keras.Sequential([
        keras.Input((5, player_embedding_dim)),
        keras.layers.Dense(encoder_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(pooled_dim, activation="relu", name="representation"),
    ], name="player_encoder")
    pooling = keras.layers.GlobalAveragePooling1D(name="team_pooling")
    teams = {}
    for side in ("home", "away"):
        identity = mask([embedding(inputs[f"{side}_ids"]), inputs[f"{side}_ids"]])
        teams[side] = pooling(encoder(identity))
    features = DurationContext(name="duration_context")(
        [teams["home"], teams["away"], inputs["minutes"]])
    if use_context:
        inputs["context"] = keras.Input((context_dim,), dtype="float32", name="context")
        checked = CheckedContext(name="checked_context")(inputs["context"])
        features = keras.layers.Concatenate(name="full_context")([features, checked])
    head = keras.Sequential([
        keras.Input((2 * pooled_dim + 2 + (context_dim if use_context else 0),)),
        keras.layers.Dense(scorer_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(1, activation="sigmoid", name="outcome_score"),
    ], name="outcome_head")
    name = "stints_embedding_only_context" if use_context else "stints_embedding_only"
    return keras.Model(inputs=inputs, outputs=head(features), name=name)
