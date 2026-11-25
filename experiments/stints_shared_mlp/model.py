"""Shared player encoder and team scorer for duration-conditional stint points.

Player identity zero is reserved for players absent from the training vocabulary.
Its embedding contribution is explicitly zero, retaining the fixed-statistics
path for those players instead of using a random, untrained identity vector.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import keras


@keras.saving.register_keras_serializable(package="StintsSharedMLP")
class UnknownEmbeddingMask(keras.layers.Layer):
    """Remove the identity contribution for the reserved unknown-player ID."""

    def call(self, inputs):
        embeddings, player_ids = inputs
        known = keras.ops.cast(keras.ops.not_equal(player_ids, 0), embeddings.dtype)
        return embeddings * keras.ops.expand_dims(known, axis=-1)


@keras.saving.register_keras_serializable(package="StintsSharedMLP")
class TeamContext(keras.layers.Layer):
    """Concatenate own team, opposing team, and the team's venue indicator."""

    def __init__(self, home_flag, **kwargs):
        super().__init__(**kwargs)
        if home_flag not in (0, 1):
            raise ValueError("home_flag must be zero or one")
        self.home_flag = int(home_flag)

    def call(self, inputs):
        own, opposing = inputs
        flag = keras.ops.ones_like(own[..., :1]) * self.home_flag
        return keras.ops.concatenate([own, opposing, flag], axis=-1)

    def get_config(self):
        return dict(super().get_config(), home_flag=self.home_flag)


def build_model(num_players, feature_count=507, player_embedding_dim=8,
                encoder_hidden_dim=64, pooled_dim=32, scorer_hidden_dim=32,
                embedding_l2=1e-4):
    """Return a model predicting ``[home_points, away_points]`` for each stint.

    ``num_players`` includes the reserved unknown-player ID zero. Inputs are
    home/away statistics ``(batch, 5, feature_count)``, home/away integer IDs
    ``(batch, 5)``, and positive stint minutes ``(batch, 1)``. The same embedding,
    player encoder, pooling operator, and scoring network serve both teams.
    Home advantage is supplied through each scoring context's venue flag.
    """
    dimensions = dict(num_players=num_players, feature_count=feature_count,
                      player_embedding_dim=player_embedding_dim,
                      encoder_hidden_dim=encoder_hidden_dim, pooled_dim=pooled_dim,
                      scorer_hidden_dim=scorer_hidden_dim)
    for name, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(embedding_l2, bool) or not isinstance(embedding_l2, Real)
            or not math.isfinite(embedding_l2) or embedding_l2 < 0):
        raise ValueError("embedding_l2 must be finite and nonnegative")
    num_players, feature_count, player_embedding_dim, encoder_hidden_dim, pooled_dim, scorer_hidden_dim = (
        int(dimensions[name]) for name in (
            "num_players", "feature_count", "player_embedding_dim", "encoder_hidden_dim",
            "pooled_dim", "scorer_hidden_dim"))

    inputs = dict(
        home_stats=keras.Input((5, feature_count), dtype="float32", name="home_stats"),
        away_stats=keras.Input((5, feature_count), dtype="float32", name="away_stats"),
        home_ids=keras.Input((5,), dtype="int32", name="home_ids"),
        away_ids=keras.Input((5,), dtype="int32", name="away_ids"),
        minutes=keras.Input((1,), dtype="float32", name="minutes"),
    )
    player_embeddings = keras.layers.Embedding(
        num_players, player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(float(embedding_l2)),
        name="player_embeddings")
    unknown_mask = UnknownEmbeddingMask(name="unknown_embedding_mask")
    encoder = keras.Sequential([
        keras.Input((5, feature_count + player_embedding_dim)),
        keras.layers.Dense(encoder_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(pooled_dim, activation="relu", name="representation"),
    ], name="player_encoder")
    pooling = keras.layers.GlobalAveragePooling1D(name="team_pooling")
    scorer = keras.Sequential([
        keras.Input((2 * pooled_dim + 1,)),
        keras.layers.Dense(scorer_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(1, activation="softplus", name="points_per_minute"),
    ], name="shared_scorer")

    representations = {}
    for side in ("home", "away"):
        identity = unknown_mask([player_embeddings(inputs[f"{side}_ids"]),
                                 inputs[f"{side}_ids"]])
        features = keras.layers.Concatenate(name=f"{side}_player_features")(
            [inputs[f"{side}_stats"], identity])
        representations[side] = pooling(encoder(features))

    home_context = TeamContext(1, name="home_context")(
        [representations["home"], representations["away"]])
    away_context = TeamContext(0, name="away_context")(
        [representations["away"], representations["home"]])
    home_rate, away_rate = scorer(home_context), scorer(away_context)
    home_points = keras.layers.Multiply(name="home_points")([home_rate, inputs["minutes"]])
    away_points = keras.layers.Multiply(name="away_points")([away_rate, inputs["minutes"]])
    points = keras.layers.Concatenate(name="points")([home_points, away_points])
    return keras.Model(inputs=inputs, outputs=points, name="stints_shared_mlp")
