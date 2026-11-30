"""Replace teammate attention with a time-weighted message for each pair."""

import keras
from keras import ops

from nba_lineup_demo.models.attention import DROPOUT, HEADS, HEAD_WIDTH, WIDTH
from nba_lineup_demo.models.coplay import CoplayBackbone, _model_inputs
from nba_lineup_demo.models.ridge import CORE_INPUTS


MODEL_ID = "ridge_teammate_pair_mlp"
PAIR_HIDDEN_WIDTH = 43


@keras.saving.register_keras_serializable(package="whole_game_teammate_pair_mlp")
class TimeWeightedPairMessages(keras.layers.Layer):
    """Make a directed message for each pair and pool by observed overlap."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pair_hidden = keras.layers.Dense(PAIR_HIDDEN_WIDTH, name="pair_hidden")
        self.message_projection = keras.layers.Dense(WIDTH, name="message_projection")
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
        query_shape = input_shape[0]
        self.pair_hidden.build((None, 2 * WIDTH))
        self.message_projection.build((None, PAIR_HIDDEN_WIDTH))
        self.attention_norm.build(query_shape)
        self.feed_forward.build(query_shape)
        self.feed_forward_norm.build(query_shape)
        super().build(input_shape)

    def call(self, inputs, training=False):
        query, context, overlap, query_active, key_active = inputs
        pair_mask = ((overlap > 0)
                     & ops.expand_dims(query_active, axis=2)
                     & ops.expand_dims(key_active, axis=1))
        observed = ops.where(pair_mask, overlap, 0.0)
        overlap_weights = ops.divide_no_nan(observed, ops.sum(observed, axis=-1, keepdims=True))

        # Factor the first dense layer on [query, context] across roster slots.
        query_kernel, key_kernel = ops.split(self.pair_hidden.kernel, 2, axis=0)
        query_hidden = ops.matmul(query, query_kernel) + self.pair_hidden.bias
        key_hidden = ops.matmul(context, key_kernel)
        hidden = ops.relu(ops.expand_dims(query_hidden, axis=2) + ops.expand_dims(key_hidden, axis=1))

        # Project after the weighted sum. The four output groups get independent
        # weight-dropout masks, as in the original teammate block.
        weights = ops.repeat(ops.expand_dims(overlap_weights, axis=1), HEADS, axis=1)
        dropped = self.weight_dropout(weights, training=training)
        pooled = ops.einsum("bhqk,bqkf->bqhf", dropped, hidden)
        kernel = ops.reshape(self.message_projection.kernel, (PAIR_HIDDEN_WIDTH, HEADS, HEAD_WIDTH))
        bias = ops.reshape(self.message_projection.bias, (HEADS, HEAD_WIDTH))
        weight_total = ops.transpose(ops.sum(dropped, axis=-1), (0, 2, 1))
        message = ops.einsum("bqhf,fhc->bqhc", pooled, kernel)
        message += ops.expand_dims(weight_total, axis=-1) * bias

        message = ops.reshape(message, (ops.shape(query)[0], ops.shape(query)[1], WIDTH))
        states = self.attention_norm(query + self.output_dropout(message, training=training))
        states = self.feed_forward_norm(states + self.feed_forward(states, training=training))
        states = ops.where(ops.expand_dims(query_active, axis=-1), states, 0.0)
        return states, {"pair_mask": pair_mask, "overlap_weights": overlap_weights}


@keras.saving.register_keras_serializable(package="whole_game_teammate_pair_mlp")
class PairMLPBackbone(CoplayBackbone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.teammate = TimeWeightedPairMessages(name="teammate_pair_messages")


def build_pair_mlp(roster_width, _home_bias, ridge_model):
    """Build the ridge correction's fit and clean game prediction views."""
    inputs = _model_inputs(roster_width)
    correction = PairMLPBackbone(zero_output=True, name="coplay_backbone")(inputs)
    offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")([offset, correction])
    fit = keras.Model({**inputs, "ridge_offset": offset}, fit_logit, name=f"fit_{MODEL_ID}")

    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    export = keras.Model(
        inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
        name=MODEL_ID,
    )
    return fit, export
