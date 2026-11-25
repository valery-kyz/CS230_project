"""Shared player representations with a duration-conditioned outcome head."""
from __future__ import annotations

import math
from numbers import Integral, Real

import keras
import tensorflow as tf

from experiments.stints_shared_mlp.model import UnknownEmbeddingMask


@keras.saving.register_keras_serializable(package="StintsOutcomeLabels")
class DurationContext(keras.layers.Layer):
    """Keep home/away order and supply positive minutes plus log-minutes."""

    def call(self, inputs):
        home, away, minutes = inputs
        minutes = tf.cast(minutes, home.dtype)
        tf.debugging.assert_all_finite(minutes, "Stint minutes must be finite")
        tf.debugging.assert_positive(minutes, "Stint minutes must be positive")
        return keras.ops.concatenate([home, away, minutes, keras.ops.log(minutes)], axis=-1)


def build_model(num_players, feature_count=507, player_embedding_dim=8,
                encoder_hidden_dim=64, pooled_dim=32, scorer_hidden_dim=32,
                embedding_l2=1e-4):
    """Predict one home outcome score in [0, 1], conditional on actual duration.

    Player ID zero is masked to a zero identity vector. Both lineups share the
    embedding table, player encoder and mean pooling. The head sees ordered
    home/away team representations and duration directly, allowing duration to
    change the predicted outcome rather than merely scaling predicted points.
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
    dimensions = {name: int(value) for name, value in dimensions.items()}
    num_players, feature_count = dimensions["num_players"], dimensions["feature_count"]
    player_embedding_dim = dimensions["player_embedding_dim"]
    encoder_hidden_dim, pooled_dim = dimensions["encoder_hidden_dim"], dimensions["pooled_dim"]
    scorer_hidden_dim = dimensions["scorer_hidden_dim"]
    inputs = dict(
        home_stats=keras.Input((5, feature_count), dtype="float32", name="home_stats"),
        away_stats=keras.Input((5, feature_count), dtype="float32", name="away_stats"),
        home_ids=keras.Input((5,), dtype="int32", name="home_ids"),
        away_ids=keras.Input((5,), dtype="int32", name="away_ids"),
        minutes=keras.Input((1,), dtype="float32", name="minutes"),
    )
    embeddings = keras.layers.Embedding(
        num_players, player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(float(embedding_l2)),
        name="player_embeddings")
    mask = UnknownEmbeddingMask(name="unknown_embedding_mask")
    encoder = keras.Sequential([
        keras.Input((5, feature_count + player_embedding_dim)),
        keras.layers.Dense(encoder_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(pooled_dim, activation="relu", name="representation"),
    ], name="player_encoder")
    pooling = keras.layers.GlobalAveragePooling1D(name="team_pooling")
    representations = {}
    for side in ("home", "away"):
        identity = mask([embeddings(inputs[f"{side}_ids"]), inputs[f"{side}_ids"]])
        fixed_and_identity = keras.layers.Concatenate(name=f"{side}_player_features")(
            [inputs[f"{side}_stats"], identity])
        representations[side] = pooling(encoder(fixed_and_identity))
    context = DurationContext(name="duration_context")(
        [representations["home"], representations["away"], inputs["minutes"]])
    head = keras.Sequential([
        keras.Input((2 * pooled_dim + 2,)),
        keras.layers.Dense(scorer_hidden_dim, activation="relu", name="hidden"),
        keras.layers.Dense(1, activation="sigmoid", name="outcome_score"),
    ], name="outcome_head")
    return keras.Model(inputs=inputs, outputs=head(context), name="stints_outcome_labels")
