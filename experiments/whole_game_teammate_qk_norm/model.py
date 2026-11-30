"""Bound the learned scores in teammate attention using unit queries and keys."""

from math import log, sqrt

import keras
from keras import ops

from nba_lineup_demo.models.attention import (
    HEADS, HEAD_WIDTH, WIDTH, CoplayAttentionBlock, _masked_softmax,
)
from nba_lineup_demo.models.coplay import CoplayBackbone, _model_inputs
from nba_lineup_demo.models.ridge import CORE_INPUTS


SCORE_SCALE = sqrt(HEAD_WIDTH)


def _unit_vectors(vectors):
    norm_squared = ops.sum(ops.square(vectors), axis=-1, keepdims=True)
    return vectors / ops.sqrt(ops.maximum(norm_squared, 1e-12))


@keras.saving.register_keras_serializable(package="teammate_qk_norm")
class NormalizedTeammateAttention(CoplayAttentionBlock):
    def __init__(self, use_shared_time=True, learn_head_scales=False, **kwargs):
        super().__init__(**kwargs)
        self.use_shared_time = use_shared_time
        self.learn_head_scales = learn_head_scales
        if learn_head_scales:
            self.log_head_scales = self.add_weight(
                name="log_head_scales", shape=(HEADS,),
                initializer=keras.initializers.Constant(log(SCORE_SCALE)),
            )

    def _pair_logit_bias(self, query):
        return None

    def call(self, inputs, training=False):
        query, context, overlap, query_active, key_active = inputs
        pair_mask = ((overlap > 0)
                     & ops.expand_dims(query_active, axis=2)
                     & ops.expand_dims(key_active, axis=1))
        log_prior = ops.zeros_like(overlap)
        if self.use_shared_time:
            observed = ops.where(pair_mask, overlap, 0.0)
            row_total = ops.sum(observed, axis=-1, keepdims=True)
            log_share = (ops.log(ops.where(pair_mask, overlap, 1.0))
                         - ops.log(ops.where(row_total > 0, row_total, 1.0)))
            log_prior = ops.where(pair_mask, log_share, 0.0)

        queries = _unit_vectors(self._split_heads(self.query_projection(query)))
        keys = _unit_vectors(self._split_heads(self.key_projection(context)))
        values = self._split_heads(self.value_projection(context))
        scale = SCORE_SCALE
        if self.learn_head_scales:
            scale = ops.reshape(ops.exp(self.log_head_scales), (1, HEADS, 1, 1))
        dots = scale * ops.einsum("bqhd,bkhd->bhqk", queries, keys)
        logits = dots + ops.expand_dims(log_prior, axis=1)
        pair_bias = self._pair_logit_bias(query)
        if pair_bias is not None:
            logits += ops.expand_dims(pair_bias, axis=1)
        weights = _masked_softmax(logits, pair_mask)

        dropped = self.weight_dropout(weights, training=training)
        attended = ops.einsum("bhqk,bkhd->bqhd", dropped, values)
        batch, players, _ = ops.shape(query)
        attended = self.output_projection(ops.reshape(attended, (batch, players, WIDTH)))
        attended = self.output_dropout(attended, training=training)
        states = self.attention_norm(query + attended)
        states = self.feed_forward_norm(states + self.feed_forward(states, training=training))
        states = ops.where(ops.expand_dims(query_active, axis=-1), states, 0.0)
        details = {
            "scaled_dot_products": dots,
            "log_overlap_prior": log_prior,
            "attention_weights": weights,
            "pair_mask": pair_mask,
        }
        if pair_bias is not None:
            details["pair_logit_bias"] = pair_bias
        return states, details

    def get_config(self):
        return {**super().get_config(), "use_shared_time": self.use_shared_time,
                "learn_head_scales": self.learn_head_scales}


@keras.saving.register_keras_serializable(package="teammate_qk_norm")
class NormalizedTeammateBackbone(CoplayBackbone):
    teammate_layer = NormalizedTeammateAttention

    def __init__(self, use_shared_time=True, learn_head_scales=False, **kwargs):
        super().__init__(**kwargs)
        self.use_shared_time = use_shared_time
        self.learn_head_scales = learn_head_scales
        self.teammate = self.teammate_layer(
            use_shared_time=use_shared_time, learn_head_scales=learn_head_scales, name="teammate_attention",
        )

    def get_config(self):
        return {**super().get_config(), "use_shared_time": self.use_shared_time,
                "learn_head_scales": self.learn_head_scales}


def model_ids(use_shared_time, learn_head_scales=False):
    standalone = "qk_norm_attention" if use_shared_time else "qk_norm_mask_only_attention"
    if learn_head_scales:
        standalone += "_learned_scale"
    return standalone, f"ridge_{standalone}"


def build_normalized_attention(roster_width, home_bias=0.0, ridge_model=None, *, use_shared_time=True,
                               learn_head_scales=False, backbone_type=NormalizedTeammateBackbone, names=None):
    """Create shared fitting and export models using the reference input contract."""
    standalone, hybrid = names if names is not None else model_ids(use_shared_time, learn_head_scales)
    inputs = _model_inputs(roster_width)
    settings = {"use_shared_time": use_shared_time, "learn_head_scales": learn_head_scales,
                "name": "coplay_backbone"}
    if ridge_model is None:
        logit = backbone_type(home_bias=home_bias, **settings)(inputs)
        return (
            keras.Model(inputs, logit, name=f"fit_{standalone}"),
            keras.Model(inputs, {"logit": logit}, name=standalone),
        )

    correction = backbone_type(zero_output=True, **settings)(inputs)
    offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")([offset, correction])
    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    return (
        keras.Model({**inputs, "ridge_offset": offset}, fit_logit, name=f"fit_{hybrid}"),
        keras.Model(inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
                    name=hybrid),
    )
