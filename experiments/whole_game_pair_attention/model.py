"""Learn a bounded teammate pair bias directly from game winner BCE."""

import keras
import numpy as np
from keras import ops

from ..whole_game_teammate_qk_norm.model import (
    NormalizedTeammateAttention, NormalizedTeammateBackbone, build_normalized_attention,
)


PAIR_BIAS_LIMIT = 2.0
PAIR_HIDDEN_WIDTH = 16
MODEL_ID = "ridge_qk_pair_attention"


@keras.saving.register_keras_serializable(package="whole_game_pair_attention")
class PairBiasedTeammateAttention(NormalizedTeammateAttention):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pair_norm = keras.layers.LayerNormalization(center=False, scale=False)
        self.pair_hidden = keras.layers.Dense(PAIR_HIDDEN_WIDTH, activation="relu")
        self.pair_score = keras.layers.Dense(1, use_bias=False, kernel_initializer="zeros")
        self.pair_gate = self.add_weight(name="pair_gate", shape=(), initializer="ones", trainable=False)

    def build(self, input_shape):
        query_shape = input_shape[0]
        roster_width = query_shape[-2]
        left, right = np.triu_indices(roster_width, k=1)
        self.pair_left, self.pair_right = left.astype(np.int32), right.astype(np.int32)
        # The last index is the zero-bias sentinel for self-attention.
        self.pair_lookup = np.full((roster_width, roster_width), len(left), dtype=np.int32)
        self.pair_lookup[left, right] = self.pair_lookup[right, left] = np.arange(len(left))
        self.pair_norm.build(query_shape)
        self.pair_hidden.build((None, len(left), 2 * query_shape[-1]))
        self.pair_score.build((None, len(left), PAIR_HIDDEN_WIDTH))
        super().build(input_shape)

    def _pair_logit_bias(self, query):
        profiles = self.pair_norm(query)
        left = ops.take(profiles, self.pair_left, axis=1)
        right = ops.take(profiles, self.pair_right, axis=1)
        features = ops.concatenate((left * right, ops.abs(left - right)), axis=-1)
        pair = ops.squeeze(self.pair_score(self.pair_hidden(features)), axis=-1)
        bias = self.pair_gate * PAIR_BIAS_LIMIT * ops.tanh(pair)
        return ops.take(ops.concatenate((bias, ops.zeros_like(bias[:, :1])), axis=1),
                        self.pair_lookup, axis=1)


@keras.saving.register_keras_serializable(package="whole_game_pair_attention")
class PairBiasedBackbone(NormalizedTeammateBackbone):
    teammate_layer = PairBiasedTeammateAttention


def build_pair_attention(roster_width, home_bias=0.0, ridge_model=None):
    return build_normalized_attention(
        roster_width, home_bias, ridge_model,
        backbone_type=PairBiasedBackbone, names=("qk_pair_attention", MODEL_ID),
    )
