"""Matched identity, context and additive models for stint outcome credit.

The plain MLP delegates to the previous builder so an unchanged seed and width
produce exactly the same initial weights. Identity masking for the no-ID
training ablation is performed by the data runner, not by changing the model.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import keras
import tensorflow as tf

from experiments.stints_outcome_labels.model import DurationContext, build_model as build_original_mlp
from experiments.stints_shared_mlp.model import UnknownEmbeddingMask


VARIANTS = ("mlp", "mlp_context", "context_only", "additive", "additive_context")


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _regularization(name, value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


@keras.saving.register_keras_serializable(package="StintsModelImprovements")
class CheckedContext(keras.layers.Layer):
    """Reject nonfinite pre-stint metadata before it enters a prediction head."""

    def call(self, context):
        tf.debugging.assert_all_finite(context, "Pre-stint context must be finite")
        return context


@keras.saving.register_keras_serializable(package="StintsModelImprovements")
class ContextWithDuration(keras.layers.Layer):
    """Supply actual exposure and log exposure alongside pre-stint context."""

    def call(self, inputs):
        context, minutes = inputs
        minutes = tf.cast(minutes, context.dtype)
        tf.debugging.assert_all_finite(minutes, "Stint minutes must be finite")
        tf.debugging.assert_positive(minutes, "Stint minutes must be positive")
        tf.debugging.assert_all_finite(context, "Pre-stint context must be finite")
        return keras.ops.concatenate([minutes, keras.ops.log(minutes), context], axis=-1)


@keras.saving.register_keras_serializable(package="StintsModelImprovements")
class PlayerContrast(keras.layers.Layer):
    """Sum the same scalar player effects for home and away, with opposite signs."""

    def call(self, inputs):
        home, away = inputs
        return keras.ops.sum(home, axis=1) - keras.ops.sum(away, axis=1)


@keras.saving.register_keras_serializable(package="StintsModelImprovements")
class ExposureLogit(keras.layers.Layer):
    """Scale player contrast by sqrt(minutes), retaining one learned home bias.

    This is an exposure-conditioned logistic baseline, not a causal player
    rating. At equal player effects the predicted outcome score is 0.5 before
    the home bias is learned. Known players share one effect across all stints.
    """

    def build(self, input_shape):
        self.home_bias = self.add_weight(name="home_bias", shape=(1,),
                                         initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        contrast, minutes = inputs
        minutes = tf.cast(minutes, contrast.dtype)
        tf.debugging.assert_all_finite(minutes, "Stint minutes must be finite")
        tf.debugging.assert_positive(minutes, "Stint minutes must be positive")
        return keras.ops.sqrt(minutes) * contrast + self.home_bias


def _mlp_context(num_players, dimensions, embedding_l2):
    feature_count, embedding_dim, hidden, pooled, head_hidden, context_dim = (
        dimensions[name] for name in ("feature_count", "player_embedding_dim", "encoder_hidden_dim",
                                     "pooled_dim", "scorer_hidden_dim", "context_dim"))
    inputs = dict(
        home_stats=keras.Input((5, feature_count), dtype="float32", name="home_stats"),
        away_stats=keras.Input((5, feature_count), dtype="float32", name="away_stats"),
        home_ids=keras.Input((5,), dtype="int32", name="home_ids"),
        away_ids=keras.Input((5,), dtype="int32", name="away_ids"),
        minutes=keras.Input((1,), dtype="float32", name="minutes"),
        context=keras.Input((context_dim,), dtype="float32", name="context"),
    )
    embedding = keras.layers.Embedding(num_players, embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(embedding_l2), name="player_embeddings")
    mask = UnknownEmbeddingMask(name="unknown_embedding_mask")
    encoder = keras.Sequential([
        keras.Input((5, feature_count + embedding_dim)),
        keras.layers.Dense(hidden, activation="relu", name="hidden"),
        keras.layers.Dense(pooled, activation="relu", name="representation"),
    ], name="player_encoder")
    pool = keras.layers.GlobalAveragePooling1D(name="team_pooling")
    teams = {}
    for side in ("home", "away"):
        identity = mask([embedding(inputs[f"{side}_ids"]), inputs[f"{side}_ids"]])
        player_features = keras.layers.Concatenate(name=f"{side}_player_features")(
            [inputs[f"{side}_stats"], identity])
        teams[side] = pool(encoder(player_features))
    duration = DurationContext(name="duration_context")([teams["home"], teams["away"], inputs["minutes"]])
    checked = CheckedContext(name="checked_context")(inputs["context"])
    combined = keras.layers.Concatenate(name="full_context")([duration, checked])
    head = keras.Sequential([
        keras.Input((2 * pooled + 2 + context_dim,)),
        keras.layers.Dense(head_hidden, activation="relu", name="hidden"),
        keras.layers.Dense(1, activation="sigmoid", name="outcome_score"),
    ], name="outcome_head")
    return keras.Model(inputs, head(combined), name="stints_mlp_context")


def _context_only(context_dim, hidden):
    inputs = dict(minutes=keras.Input((1,), dtype="float32", name="minutes"),
                  context=keras.Input((context_dim,), dtype="float32", name="context"))
    features = ContextWithDuration(name="context_features")([inputs["context"], inputs["minutes"]])
    head = keras.Sequential([
        keras.Input((context_dim + 2,)),
        keras.layers.Dense(hidden, activation="relu", name="hidden"),
        keras.layers.Dense(1, activation="sigmoid", name="outcome_score"),
    ], name="outcome_head")
    return keras.Model(inputs, head(features), name="stints_context_only")


def _additive(num_players, context_dim, additive_l2, use_context):
    inputs = dict(home_ids=keras.Input((5,), dtype="int32", name="home_ids"),
                  away_ids=keras.Input((5,), dtype="int32", name="away_ids"),
                  minutes=keras.Input((1,), dtype="float32", name="minutes"))
    effects = keras.layers.Embedding(num_players, 1, embeddings_initializer="zeros",
        embeddings_regularizer=keras.regularizers.L2(additive_l2), name="player_effects")
    mask = UnknownEmbeddingMask(name="unknown_effect_mask")
    home = mask([effects(inputs["home_ids"]), inputs["home_ids"]])
    away = mask([effects(inputs["away_ids"]), inputs["away_ids"]])
    contrast = PlayerContrast(name="player_contrast")([home, away])
    logit = ExposureLogit(name="exposure_logit")([contrast, inputs["minutes"]])
    if use_context:
        inputs["context"] = keras.Input((context_dim,), dtype="float32", name="context")
        context = CheckedContext(name="checked_context")(inputs["context"])
        context_logit = keras.layers.Dense(1, use_bias=False, kernel_initializer="zeros",
                                           name="context_effect")(context)
        logit = keras.layers.Add(name="total_logit")([logit, context_logit])
    score = keras.layers.Activation("sigmoid", name="outcome_score")(logit)
    return keras.Model(inputs, score, name="stints_additive_context" if use_context else "stints_additive")


def build_model(num_players, variant, feature_count=507, player_embedding_dim=8,
                encoder_hidden_dim=64, pooled_dim=32, scorer_hidden_dim=32,
                embedding_l2=1e-4, context_dim=6, additive_l2=1e-4):
    """Build one of the five matched model families with only required inputs.

    ``mlp`` is exactly the previous outcome-score model. ``mlp_context`` adds
    pre-stint metadata to the same shared encoder. ``context_only`` omits all
    lineup information. Additive models sum one shared scalar per player,
    compare the teams, and scale their contrast by sqrt(actual minutes).
    ``additive_context`` adds a linear pre-stint-context term to that logit.

    To disable identity for the MLP, keep its architecture unchanged and supply
    zero IDs throughout fitting/evaluation, with embedding_l2=0.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    dimensions = {name: _positive_integer(name, value) for name, value in dict(
        num_players=num_players, feature_count=feature_count, player_embedding_dim=player_embedding_dim,
        encoder_hidden_dim=encoder_hidden_dim, pooled_dim=pooled_dim,
        scorer_hidden_dim=scorer_hidden_dim, context_dim=context_dim).items()}
    embedding_l2 = _regularization("embedding_l2", embedding_l2)
    additive_l2 = _regularization("additive_l2", additive_l2)
    num_players = dimensions.pop("num_players")
    if variant == "mlp":
        return build_original_mlp(num_players, embedding_l2=embedding_l2,
                                  **{name: value for name, value in dimensions.items() if name != "context_dim"})
    if variant == "mlp_context":
        return _mlp_context(num_players, dimensions, embedding_l2)
    if variant == "context_only":
        return _context_only(dimensions["context_dim"], dimensions["scorer_hidden_dim"])
    return _additive(num_players, dimensions["context_dim"], additive_l2, variant == "additive_context")
