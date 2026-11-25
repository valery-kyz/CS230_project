"""Permutation-equivariant attention with explicit log-minute key priors."""
import math
from numbers import Integral

import keras
import tensorflow as tf

from experiments.stints_shared_mlp.model import UnknownEmbeddingMask
from experiments.whole_game_player_vectors.model import MinutePool, TeamFeatures, HomeLogit


@keras.saving.register_keras_serializable(package="WholeGameAttention128")
class MinuteFeatures(keras.layers.Layer):
    def call(self, values):
        statistics, identity, weights = values
        tf.debugging.assert_all_finite(weights, "Player minutes must be finite")
        tf.debugging.assert_greater_equal(weights, 0.)
        total = tf.reduce_sum(weights, axis=1, keepdims=True)
        tf.debugging.assert_positive(total)
        share = weights/total
        features = tf.concat([statistics, identity, share[..., None]], axis=-1)
        return tf.where(weights[..., None] > 0, features, tf.zeros_like(features))


@keras.saving.register_keras_serializable(package="WholeGameAttention128")
class MinuteAttention(keras.layers.Layer):
    """Multi-head attention: softmax(QK'/sqrt(d) + log(key minute share))."""
    def __init__(self, width=128, heads=4, dropout=.1, **kwargs):
        super().__init__(**kwargs)
        if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (width, heads)) or width % heads:
            raise ValueError("Attention width must be divisible by the positive head count")
        if isinstance(dropout, bool) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("Invalid attention dropout")
        self.width, self.heads, self.dropout_rate = int(width), int(heads), float(dropout)
        self.query = keras.layers.Dense(width, name="query")
        self.key = keras.layers.Dense(width, name="key")
        self.value = keras.layers.Dense(width, name="value")
        self.projection = keras.layers.Dense(width, name="projection")
        self.dropout = keras.layers.Dropout(dropout)

    def build(self, input_shape):
        self.query.build(input_shape[0])
        self.key.build(input_shape[1])
        self.value.build(input_shape[1])
        self.projection.build((*input_shape[0][:-1], self.width))
        super().build(input_shape)

    def get_config(self):
        return super().get_config() | dict(width=self.width, heads=self.heads, dropout=self.dropout_rate)

    def _heads(self, values):
        shape = tf.shape(values)
        return tf.transpose(tf.reshape(values, [shape[0], shape[1], self.heads, self.width//self.heads]), [0, 2, 1, 3])

    def probabilities(self, query, keys, key_weights):
        tf.debugging.assert_all_finite(key_weights, "Attention minutes must be finite")
        tf.debugging.assert_greater_equal(key_weights, 0.)
        total = tf.reduce_sum(key_weights, axis=1, keepdims=True)
        tf.debugging.assert_positive(total)
        active = key_weights > 0
        keys = tf.where(active[..., None], keys, tf.zeros_like(keys))
        logits = tf.matmul(self._heads(self.query(query)), self._heads(self.key(keys)), transpose_b=True)
        logits = logits/tf.sqrt(tf.cast(self.width//self.heads, logits.dtype))
        safe = tf.where(active, key_weights, tf.ones_like(key_weights))
        prior = tf.math.log(safe)-tf.math.log(total)
        logits = logits+prior[:, None, None, :]
        logits = tf.where(active[:, None, None, :], logits, tf.cast(-1e9, logits.dtype))
        return tf.nn.softmax(logits, axis=-1)

    def call(self, values, training=False):
        query, keys, query_weights, key_weights = values
        query = tf.where(query_weights[..., None] > 0, query, tf.zeros_like(query))
        keys = tf.where(key_weights[..., None] > 0, keys, tf.zeros_like(keys))
        attention = self.dropout(self.probabilities(query, keys, key_weights), training=training)
        attended = tf.matmul(attention, self._heads(self.value(keys)))
        attended = tf.transpose(attended, [0, 2, 1, 3])
        shape = tf.shape(query)
        attended = self.projection(tf.reshape(attended, [shape[0], shape[1], self.width]))
        return tf.where(query_weights[..., None] > 0, attended, tf.zeros_like(attended))


@keras.saving.register_keras_serializable(package="WholeGameAttention128")
class AttentionBlock(keras.layers.Layer):
    def __init__(self, width=128, heads=4, ffn_width=256, dropout=.1, **kwargs):
        super().__init__(**kwargs)
        self.width, self.heads, self.ffn_width, self.dropout_rate = width, heads, ffn_width, dropout
        self.attention = MinuteAttention(width, heads, dropout)
        self.residual_dropout = keras.layers.Dropout(dropout)
        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5)
        self.ffn = keras.Sequential([keras.Input((None, width)),
            keras.layers.Dense(ffn_width, activation="relu"), keras.layers.Dropout(dropout),
            keras.layers.Dense(width), keras.layers.Dropout(dropout)])
        self.ffn_norm = keras.layers.LayerNormalization(epsilon=1e-5)

    def build(self, input_shape):
        self.attention.build(input_shape)
        self.attention_norm.build(input_shape[0])
        self.ffn_norm.build(input_shape[0])
        super().build(input_shape)

    def get_config(self):
        return super().get_config() | dict(width=self.width, heads=self.heads,
            ffn_width=self.ffn_width, dropout=self.dropout_rate)

    def call(self, values, training=False):
        query, _, query_weights, _ = values
        attended = self.attention(values, training=training)
        result = self.attention_norm(query+self.residual_dropout(attended, training=training))
        result = self.ffn_norm(result+self.ffn(result, training=training))
        return tf.where(query_weights[..., None] > 0, result, tf.zeros_like(result))


def build_model(num_players, max_players=15, feature_count=507, player_embedding_dim=128,
                state_dim=128, encoder_hidden_dim=128, head_hidden_dim=128, head_second_dim=64,
                attention_heads=4, ffn_dim=256, dropout=.25, attention_dropout=.1,
                architecture="mlp", embedding_l2=0.):
    dimensions = dict(num_players=num_players, max_players=max_players, feature_count=feature_count,
        player_embedding_dim=player_embedding_dim, state_dim=state_dim, encoder_hidden_dim=encoder_hidden_dim,
        head_hidden_dim=head_hidden_dim, head_second_dim=head_second_dim, attention_heads=attention_heads, ffn_dim=ffn_dim)
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in dimensions.values()):
        raise ValueError("Layer widths must be positive integers")
    if architecture not in {"mlp", "set", "cross"} or state_dim % attention_heads:
        raise ValueError("Invalid architecture or attention-head width")
    if any(isinstance(v, bool) or not math.isfinite(v) or not 0 <= v < 1 for v in (dropout, attention_dropout)):
        raise ValueError("Invalid dropout")
    if isinstance(embedding_l2, bool) or not math.isfinite(embedding_l2) or embedding_l2 < 0:
        raise ValueError("Invalid embedding regularization")
    inputs = {}
    for side in ("home", "away"):
        inputs[f"{side}_stats"] = keras.Input((max_players, feature_count), name=f"{side}_stats")
        inputs[f"{side}_ids"] = keras.Input((max_players,), dtype="int32", name=f"{side}_ids")
        inputs[f"{side}_weights"] = keras.Input((max_players,), name=f"{side}_weights")
    embedding = keras.layers.Embedding(num_players, player_embedding_dim,
        embeddings_regularizer=keras.regularizers.L2(embedding_l2), name="player_embeddings")
    unknown = UnknownEmbeddingMask(name="unknown_embedding_mask")
    features = MinuteFeatures(name="minute_features")
    encoder = keras.Sequential([keras.Input((max_players, feature_count+player_embedding_dim+1)),
        keras.layers.Dense(encoder_hidden_dim, activation="relu"),
        keras.layers.Dense(state_dim, activation="relu")], name="player_encoder")
    # Build all common random parameters before architecture-specific attention,
    # keeping the 128D embedding/encoder/comparison-head initialization matched.
    states = {}
    for side in ("home", "away"):
        identity = unknown([embedding(inputs[f"{side}_ids"]), inputs[f"{side}_ids"]])
        states[side] = encoder(features([inputs[f"{side}_stats"], identity, inputs[f"{side}_weights"]]))
    scorer = keras.Sequential([keras.Input((4*state_dim,)),
        keras.layers.Dense(head_hidden_dim, activation="relu"), keras.layers.Dropout(dropout),
        keras.layers.Dense(head_second_dim, activation="relu"), keras.layers.Dropout(dropout),
        keras.layers.Dense(1)], name="outcome_head")
    if architecture in {"set", "cross"}:
        block = AttentionBlock(state_dim, attention_heads, ffn_dim, attention_dropout, name="teammate_attention")
        states = {side:block([states[side], states[side], inputs[f"{side}_weights"], inputs[f"{side}_weights"]])
                  for side in ("home", "away")}
    if architecture == "cross":
        block = AttentionBlock(state_dim, attention_heads, ffn_dim, attention_dropout, name="opponent_attention")
        own = states
        # Both updates read the same pre-cross states; neither reads an already
        # updated opponent. Actual co-play/matchup matrices are not inputs.
        states = {side:block([own[side], own[other], inputs[f"{side}_weights"], inputs[f"{other}_weights"]])
                  for side, other in (("home", "away"), ("away", "home"))}
    pool = MinutePool(name="minute_pool")
    teams = {side:pool([states[side], inputs[f"{side}_weights"]]) for side in ("home", "away")}
    pair = TeamFeatures(name="team_features")
    forward = scorer(pair([teams["home"], teams["away"]]))
    reverse = scorer(pair([teams["away"], teams["home"]]))
    logit = HomeLogit(name="home_logit")([forward, reverse])
    score = keras.layers.Activation("sigmoid", name="home_win_probability")(logit)
    return keras.Model(inputs, score, name=f"whole_game_{architecture}_{player_embedding_dim}d")
