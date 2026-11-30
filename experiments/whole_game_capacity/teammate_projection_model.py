"""Change the teammate projections of the original four-head ridge + co-play hybrid."""

import keras

from nba_lineup_demo.models.attention import WIDTH
from nba_lineup_demo.models.coplay import SCORER_DROPOUT, CoplayBackbone, _model_inputs
from nba_lineup_demo.models.ridge import CORE_INPUTS


TANH_MLP_VARIANTS = {
    "tanh_k": ("key",),
    "tanh_q": ("query",),
    "tanh_v": ("value",),
    "tanh_qk": ("query", "key"),
    "tanh_kv": ("key", "value"),
    "tanh_qv": ("query", "value"),
    "tanh_qkv": ("query", "key", "value"),
}


@keras.saving.register_keras_serializable(package="whole_game_capacity")
class TeammateProjectionBackbone(CoplayBackbone):
    def __init__(self, variant, **kwargs):
        super().__init__(**kwargs)
        self.variant = variant
        # Create the baseline layers first so their random initializers match a
        # baseline built from the same seed. Both stages keep the original call.
        legacy = {"key_mlp": ("key",), "key_value_mlp": ("key", "value"), "qk_tanh": ()}
        if variant not in legacy and variant not in TANH_MLP_VARIANTS:
            raise ValueError(f"Unknown teammate projection variant {variant!r}")
        deep = legacy[variant] if variant in legacy else TANH_MLP_VARIANTS[variant]
        bounded = variant == "qk_tanh" or variant in TANH_MLP_VARIANTS
        # Give each added projection the same starting kernel across combined
        # variants even when a preceding projection has only one layer.
        initializers = ({name: keras.initializers.GlorotUniform() for name in ("key", "value", "query")}
                        if variant in TANH_MLP_VARIANTS else {})
        for name in ("query", "key", "value"):
            projection = getattr(self.teammate, name + "_projection")
            activation = keras.activations.tanh if bounded and name != "value" else keras.activations.linear
            if name in deep:
                projection.activation = keras.activations.relu
                output = keras.layers.Dense(WIDTH, activation=activation, name=name + "_output",
                                            kernel_regularizer=projection.kernel_regularizer,
                                            kernel_initializer=initializers.get(name, "glorot_uniform"))
                setattr(self.teammate, name + "_projection",
                        keras.Sequential([projection, output], name=name + "_mlp"))
            else:
                projection.activation = activation

    def get_config(self):
        return {**super().get_config(), "variant": self.variant}


def build_projection_hybrid(variant, roster_width, ridge_model, *, scorer_dropout=SCORER_DROPOUT,
                            teammate_qk_l2=0.0, teammate_row_l2=0.0):
    """Return the training model with external ridge offsets and the self-contained export."""
    inputs = _model_inputs(roster_width)
    correction = TeammateProjectionBackbone(
        variant, zero_output=True, scorer_dropout=scorer_dropout, teammate_qk_l2=teammate_qk_l2,
        teammate_row_l2=teammate_row_l2, name="coplay_backbone",
    )(inputs)
    offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_total = keras.layers.Add(name="fit_total_logit", dtype="float64")([offset, correction])
    base = ridge_model({key: inputs[key] for key in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    return (
        keras.Model({**inputs, "ridge_offset": offset}, fit_total, name="fit_ridge_coplay_attention"),
        keras.Model(inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
                    name="ridge_coplay_attention"),
    )
