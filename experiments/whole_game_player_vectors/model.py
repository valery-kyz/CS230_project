"""539-feature player encoding, exact minute pooling and shared comparison MLP."""
import math
from numbers import Integral

import keras
import tensorflow as tf

from experiments.stints_shared_mlp.model import UnknownEmbeddingMask, TeamContext


@keras.saving.register_keras_serializable(package="WholeGamePlayerVectors")
class PlayerMask(keras.layers.Layer):
    def call(self, values):
        features, weights = values
        return tf.where(weights[..., None] > 0, features, tf.zeros_like(features))


@keras.saving.register_keras_serializable(package="WholeGamePlayerVectors")
class MinutePool(keras.layers.Layer):
    def call(self, values):
        players, weights = values
        tf.debugging.assert_all_finite(weights, "Minutes must be finite")
        tf.debugging.assert_greater_equal(weights, 0.)
        total = tf.reduce_sum(weights, axis=1, keepdims=True)
        tf.debugging.assert_positive(total)
        return tf.reduce_sum(players*(weights/total)[..., None], axis=1)


@keras.saving.register_keras_serializable(package="WholeGamePlayerVectors")
class TeamFeatures(keras.layers.Layer):
    def call(self, values):
        home, away = values
        return tf.concat([home, away, home-away, home*away], axis=-1)


@keras.saving.register_keras_serializable(package="WholeGamePlayerVectors")
class HomeLogit(keras.layers.Layer):
    def build(self, input_shape):
        self.home_bias = self.add_weight(name="home_bias", shape=(), initializer="zeros")

    def call(self, values):
        forward, reverse = values
        return forward-reverse+self.home_bias


def build_model(num_players, max_players=15, feature_count=507, player_embedding_dim=32,
                encoder_hidden_dim=64, pooled_dim=32, scorer_hidden_dim=64, dropout=.25,
                embedding_l2=0.):
    for name, value in dict(num_players=num_players, max_players=max_players, feature_count=feature_count,
            player_embedding_dim=player_embedding_dim, encoder_hidden_dim=encoder_hidden_dim,
            pooled_dim=pooled_dim, scorer_hidden_dim=scorer_hidden_dim).items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(dropout, bool) or not math.isfinite(dropout) or not 0 <= dropout < 1
            or isinstance(embedding_l2, bool) or not math.isfinite(embedding_l2) or embedding_l2 < 0):
        raise ValueError("Invalid dropout or embedding regularization")
    inputs = {}
    for side in ("home", "away"):
        inputs[f"{side}_stats"] = keras.Input((max_players, feature_count), name=f"{side}_stats")
        inputs[f"{side}_ids"] = keras.Input((max_players,), dtype="int32", name=f"{side}_ids")
        inputs[f"{side}_weights"] = keras.Input((max_players,), name=f"{side}_weights")
    embedding = keras.layers.Embedding(num_players, player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(embedding_l2), name="player_embeddings")
    unknown = UnknownEmbeddingMask(name="unknown_embedding_mask")
    mask = PlayerMask(name="player_mask")
    encoder = keras.Sequential([keras.Input((max_players, feature_count+player_embedding_dim)),
        keras.layers.Dense(encoder_hidden_dim, activation="relu"),
        keras.layers.Dense(pooled_dim, activation="relu")], name="player_encoder")
    pool = MinutePool(name="minute_pool")
    teams = {}
    for side in ("home", "away"):
        ids, weights = inputs[f"{side}_ids"], inputs[f"{side}_weights"]
        identity = unknown([embedding(ids), ids])
        features = keras.layers.Concatenate(name=f"{side}_player_features")([inputs[f"{side}_stats"], identity])
        teams[side] = pool([encoder(mask([features, weights])), weights])
    pair = TeamFeatures(name="team_features")
    forward, reverse = pair([teams["home"], teams["away"]]), pair([teams["away"], teams["home"]])
    scorer = keras.Sequential([keras.Input((4*pooled_dim,)),
        keras.layers.Dense(scorer_hidden_dim, activation="relu"), keras.layers.Dropout(dropout),
        keras.layers.Dense(pooled_dim, activation="relu"), keras.layers.Dropout(dropout),
        keras.layers.Dense(1)], name="outcome_head")
    logits = HomeLogit(name="home_logit")([scorer(forward), scorer(reverse)])
    score = keras.layers.Activation("sigmoid", name="outcome_score")(logits)
    probability = keras.Model(dict(inputs), score, name="whole_game_player_vectors_score")
    inputs = inputs | dict(minutes=keras.Input((1,), name="minutes"))
    rate_head = keras.Sequential([keras.Input((2*pooled_dim+1,)),
        keras.layers.Dense(pooled_dim, activation="relu"),
        keras.layers.Dense(1, activation="softplus",
            bias_initializer=keras.initializers.Constant(math.log(math.expm1(2.3))))], name="shared_rate_head")
    means = []
    for side, other, flag in (("home", "away", 1), ("away", "home", 0)):
        context = TeamContext(flag, name=f"{side}_rate_context")([teams[side], teams[other]])
        means.append(keras.layers.Multiply(name=f"{side}_points")([rate_head(context), inputs["minutes"]]))
    points = keras.layers.Concatenate(name="points")(means)
    network = keras.Model(inputs, dict(outcome=score, points=points), name="whole_game_player_vectors")
    return network, probability


def inference_model(network):
    inputs = {tensor.name.split(":")[0]: tensor for tensor in network.inputs if tensor.name.split(":")[0] != "minutes"}
    return keras.Model(inputs, network.output["outcome"], name="whole_game_player_vectors_score")
