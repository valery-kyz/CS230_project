"""Four-head attention with observed overlap as an additive log prior."""

from math import sqrt

import keras
from keras import ops


WIDTH = 32
HEADS = 4
HEAD_WIDTH = WIDTH // HEADS
DROPOUT = 0.10


def _masked_softmax(scores, pair_mask):
    """Normalize across observed keys and return zero for empty query rows."""
    mask = ops.expand_dims(pair_mask, axis=1)
    # A finite row floor keeps empty rows safe before the exact zero mask.
    floor = ops.min(scores, axis=-1, keepdims=True)
    peak = ops.max(ops.where(mask, scores, floor), axis=-1, keepdims=True)
    shifted = ops.where(mask, scores, peak) - peak
    weights = ops.where(mask, ops.exp(shifted), 0.0)
    return ops.divide_no_nan(weights, ops.sum(weights, axis=-1, keepdims=True))


@keras.saving.register_keras_serializable(package="nba_lineup_demo")
class CoplayAttentionBlock(keras.layers.Layer):
    """One shared-capable attention block with its inspectable tensors."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query_projection = keras.layers.Dense(WIDTH, name="query_projection")
        self.key_projection = keras.layers.Dense(WIDTH, name="key_projection")
        self.value_projection = keras.layers.Dense(WIDTH, name="value_projection")
        self.output_projection = keras.layers.Dense(WIDTH, name="output_projection")
        self.weight_dropout = keras.layers.Dropout(DROPOUT)
        self.output_dropout = keras.layers.Dropout(DROPOUT)
        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="attention_norm")
        self.feed_forward = keras.Sequential([
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(WIDTH),
            keras.layers.Dropout(DROPOUT),
        ], name="feed_forward")
        self.feed_forward_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="feed_forward_norm")

    def build(self, input_shape):
        query_shape, context_shape, *_ = input_shape
        self.query_projection.build(query_shape)
        self.key_projection.build(context_shape)
        self.value_projection.build(context_shape)
        self.output_projection.build(query_shape)
        self.attention_norm.build(query_shape)
        self.feed_forward.build(query_shape)
        self.feed_forward_norm.build(query_shape)
        super().build(input_shape)

    def _split_heads(self, projected):
        batch_size, players, _ = ops.shape(projected)
        return ops.reshape(projected, (batch_size, players, HEADS, HEAD_WIDTH))

    def call(self, inputs, training=False):
        query, context, overlap, query_active, key_active = inputs
        pair_mask = ((overlap > 0)
                     & ops.expand_dims(query_active, axis=2)
                     & ops.expand_dims(key_active, axis=1))
        observed = ops.where(pair_mask, overlap, 0.0)
        row_total = ops.sum(observed, axis=-1, keepdims=True)
        # Keep both logarithms finite, including for padded rows. The mask records
        # which entries have a prior and which must receive exactly zero weight.
        log_prior = ops.log(ops.where(pair_mask, overlap, 1.0))
        log_prior -= ops.log(ops.where(row_total > 0, row_total, 1.0))
        log_prior = ops.where(pair_mask, log_prior, 0.0)

        queries = self._split_heads(self.query_projection(query))
        keys = self._split_heads(self.key_projection(context))
        values = self._split_heads(self.value_projection(context))
        dots = ops.einsum("bqhd,bkhd->bhqk", queries, keys) / sqrt(HEAD_WIDTH)
        weights = _masked_softmax(dots + ops.expand_dims(log_prior, axis=1), pair_mask)

        dropped = self.weight_dropout(weights, training=training)
        attended = ops.einsum("bhqk,bkhd->bqhd", dropped, values)
        batch_size, query_count, _ = ops.shape(query)
        attended = self.output_projection(ops.reshape(attended, (batch_size, query_count, WIDTH)))
        attended = self.output_dropout(attended, training=training)
        states = self.attention_norm(query + attended)
        states = self.feed_forward_norm(states + self.feed_forward(states, training=training))
        states = ops.where(ops.expand_dims(query_active, axis=-1), states, 0.0)
        diagnostics = {
            "scaled_dot_products": dots,
            "log_overlap_prior": log_prior,
            "attention_weights": weights,
            "pair_mask": pair_mask,
        }
        return states, diagnostics
