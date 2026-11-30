"""Capacity and residual ablations of the demo's ridge + co-play model."""

from dataclasses import dataclass, replace
from math import sqrt

import keras
from keras import ops

from nba_lineup_demo.models.attention import DROPOUT, CoplayAttentionBlock, _masked_softmax
from nba_lineup_demo.models.coplay import CoplayBackbone, _model_inputs, build_ridge_coplay_attention
from nba_lineup_demo.models.ridge import CORE_INPUTS


@dataclass(frozen=True)
class Variant:
    description: str
    width: int = 32
    heads: int = 4
    head_width: int = 8
    encoder_hidden: int | None = None
    ff_hidden: tuple[int, ...] = (64,)
    scorer_negative_slope: float = 0.0
    teammate_skip: bool = True
    opponent_skip: bool = True


VARIANTS = {
    "0": Variant("Demo control"),
    "1": Variant("Wider player and attention vectors", width=64, head_width=16),
    "2": Variant("Wider attention only", head_width=16),
    "3": Variant("Wider player vectors with eight heads", width=64, heads=8),
    "4": Variant("Nonlinear player encoder", encoder_hidden=64),
    "5": Variant("Wider per-player feed-forward layers", ff_hidden=(128,)),
    "6": Variant("Deeper per-player feed-forward layers", ff_hidden=(40, 40)),
    "7": Variant("Leaky ReLU in the pair scorer", scorer_negative_slope=0.01),
    "8a": Variant("Remove teammate attention skip", teammate_skip=False),
    "8b": Variant("Remove opponent attention skip", opponent_skip=False),
}

# Keep the original single-change study's catalogue and default runs intact.
COMBINATIONS = {
    "2+7": replace(VARIANTS["2"], description="Wider attention and Leaky ReLU in the scorer",
                   scorer_negative_slope=VARIANTS["7"].scorer_negative_slope),
    "6+7": replace(VARIANTS["6"], description="Deeper feed-forward layers and Leaky ReLU in the scorer",
                   scorer_negative_slope=VARIANTS["7"].scorer_negative_slope),
}
ARCHITECTURES = VARIANTS | COMBINATIONS | {
    "4x32": Variant("Four 32-dimensional attention heads", head_width=32),
}


@keras.saving.register_keras_serializable(package="whole_game_capacity")
class CapacityAttentionBlock(keras.layers.Layer):
    """Apply the demo's overlap prior with configurable head and residual widths."""

    def __init__(self, variant, stage, **kwargs):
        super().__init__(**kwargs)
        self.variant = variant
        self.stage = stage
        spec = ARCHITECTURES[variant]
        self.heads = spec.heads
        self.head_width = spec.head_width
        self.inner_width = self.heads * self.head_width
        self.use_skip = spec.teammate_skip if stage == "teammate" else spec.opponent_skip
        self.query_projection = keras.layers.Dense(self.inner_width, name="query_projection")
        self.key_projection = keras.layers.Dense(self.inner_width, name="key_projection")
        self.value_projection = keras.layers.Dense(self.inner_width, name="value_projection")
        self.output_projection = keras.layers.Dense(spec.width, name="output_projection")
        self.weight_dropout = keras.layers.Dropout(DROPOUT)
        self.output_dropout = keras.layers.Dropout(DROPOUT)
        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="attention_norm")
        # Keep the same two dropout sites even when the hidden MLP gains a layer.
        self.feed_forward = keras.Sequential([
            *(keras.layers.Dense(size, activation="relu") for size in spec.ff_hidden),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(spec.width),
            keras.layers.Dropout(DROPOUT),
        ], name="feed_forward")
        self.feed_forward_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="feed_forward_norm")

    def build(self, input_shape):
        queries_shape, keys_shape, *_ = input_shape
        self.query_projection.build(queries_shape)
        self.key_projection.build(keys_shape)
        self.value_projection.build(keys_shape)
        self.output_projection.build((*queries_shape[:-1], self.inner_width))
        self.attention_norm.build(queries_shape)
        self.feed_forward.build(queries_shape)
        self.feed_forward_norm.build(queries_shape)
        super().build(input_shape)

    def _split_heads(self, vectors):
        batch_size, players, _ = ops.shape(vectors)
        return ops.reshape(vectors, (batch_size, players, self.heads, self.head_width))

    def call(self, inputs, training=False):
        players, others, overlap, active, others_active = inputs
        eligible = (overlap > 0) & ops.expand_dims(active, 2) & ops.expand_dims(others_active, 1)
        seconds = ops.sum(ops.where(eligible, overlap, 0.0), axis=-1, keepdims=True)
        log_prior = ops.log(ops.where(eligible, overlap, 1.0))
        log_prior -= ops.log(ops.where(seconds > 0, seconds, 1.0))
        log_prior = ops.where(eligible, log_prior, 0.0)

        queries = self._split_heads(self.query_projection(players))
        keys = self._split_heads(self.key_projection(others))
        values = self._split_heads(self.value_projection(others))
        dot_products = ops.einsum("bqhd,bkhd->bhqk", queries, keys) / sqrt(self.head_width)
        weights = _masked_softmax(dot_products + ops.expand_dims(log_prior, 1), eligible)
        updates = ops.einsum("bhqk,bkhd->bqhd", self.weight_dropout(weights, training=training), values)
        batch_size, count, _ = ops.shape(players)
        updates = self.output_projection(ops.reshape(updates, (batch_size, count, self.inner_width)))
        updates = self.output_dropout(updates, training=training)
        updated = self.attention_norm(players + updates if self.use_skip else updates)
        updated = self.feed_forward_norm(updated + self.feed_forward(updated, training=training))
        return ops.where(ops.expand_dims(active, -1), updated, 0.0), {
            "scaled_dot_products": dot_products, "log_overlap_prior": log_prior,
            "attention_weights": weights, "pair_mask": eligible,
        }

    def get_config(self):
        return {**super().get_config(), "variant": self.variant, "stage": self.stage}


@keras.saving.register_keras_serializable(package="whole_game_capacity")
class CapacityBackbone(CoplayBackbone):
    """Share the demo's forward pass, including both directions and antisymmetric scoring."""

    def __init__(self, variant, home_bias=0.0, zero_output=True, **kwargs):
        # Supply the configurable layers that the inherited forward pass uses.
        keras.layers.Layer.__init__(self, **kwargs)
        self.variant = variant
        self.initial_home_bias = float(home_bias)
        self.zero_output = bool(zero_output)
        spec = ARCHITECTURES[variant]
        if spec.encoder_hidden is None:
            self.projection = keras.layers.Dense(spec.width, name="player_projection")
        else:
            self.projection = keras.Sequential([
                keras.layers.Dense(spec.encoder_hidden, activation="relu"),
                keras.layers.Dense(spec.width),
            ], name="player_projection")

        def make_attention(stage, use_skip):
            name = f"{stage}_attention"
            if (spec.width, spec.heads, spec.head_width, spec.ff_hidden, use_skip) == (32, 4, 8, (64,), True):
                return CoplayAttentionBlock(name=name)
            return CapacityAttentionBlock(variant, stage, name=name)

        self.teammate = make_attention("teammate", spec.teammate_skip)
        self.opponent = make_attention("opponent", spec.opponent_skip)

        def scorer_hidden(units):
            activation = "relu"
            if spec.scorer_negative_slope:
                activation = keras.layers.LeakyReLU(negative_slope=spec.scorer_negative_slope)
            return keras.layers.Dense(units, activation=activation, name=f"pair_hidden_{units}")

        self.scorer = keras.Sequential([
            scorer_hidden(64), keras.layers.Dropout(0.25),
            scorer_hidden(32), keras.layers.Dropout(0.25),
            keras.layers.Dense(1, kernel_initializer="zeros" if zero_output else "glorot_uniform",
                               name="pair_score"),
        ], name="pair_scorer")

    def build(self, input_shape):
        width = ARCHITECTURES[self.variant].width
        self.projection.build(input_shape["home"])
        player_shape = (*input_shape["home"][:-1], width)
        mask_shape = input_shape["home_weights"]
        block_shapes = (player_shape, player_shape, input_shape["cross_coplay"], mask_shape, mask_shape)
        self.teammate.build(block_shapes)
        self.opponent.build(block_shapes)
        self.scorer.build((input_shape["home"][0], 4 * width))
        self.home_bias = self.add_weight(name="home_bias", shape=(),
                                         initializer=keras.initializers.Constant(self.initial_home_bias))
        keras.layers.Layer.build(self, input_shape)

    def get_config(self):
        return {**keras.layers.Layer.get_config(self), "variant": self.variant,
                "home_bias": self.initial_home_bias, "zero_output": self.zero_output}


def build_hybrid(variant, roster_width, ridge_model):
    """Return scalar-logit fit and named-logit export models that share the correction."""
    if variant == "0":
        return build_ridge_coplay_attention(roster_width, ridge_model)
    inputs = _model_inputs(roster_width)
    correction = CapacityBackbone(variant, name="coplay_backbone")(inputs)
    offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_total = keras.layers.Add(name="fit_total_logit", dtype="float64")([offset, correction])
    fit = keras.Model({**inputs, "ridge_offset": offset}, fit_total, name="fit_ridge_coplay_attention")
    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    export = keras.Model(inputs, {
        "base_logit": base, "correction_logit": correction, "total_logit": total,
    }, name="ridge_coplay_attention")
    return fit, export
