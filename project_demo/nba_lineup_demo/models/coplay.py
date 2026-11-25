"""Shared co-play backbone and the standalone and ridge-correction builders."""

import keras
from keras import ops

from .attention import WIDTH, CoplayAttentionBlock
from .ridge import CORE_INPUTS, roster_inputs


OVERLAP_INPUTS = ("home_coplay", "away_coplay", "cross_coplay")
ATTENTION_INPUTS = CORE_INPUTS + OVERLAP_INPUTS


@keras.saving.register_keras_serializable(package="nba_lineup_demo")
class CoplayBackbone(keras.layers.Layer):
    """Project both rosters, attend in two stages, and score their difference."""

    def __init__(self, home_bias=0.0, zero_output=False, **kwargs):
        super().__init__(**kwargs)
        self.initial_home_bias = float(home_bias)
        self.zero_output = bool(zero_output)
        self.projection = keras.layers.Dense(WIDTH, name="player_projection")
        self.teammate = CoplayAttentionBlock(name="teammate_attention")
        self.opponent = CoplayAttentionBlock(name="opponent_attention")
        self.scorer = keras.Sequential([
            keras.layers.Dense(64, activation="relu", name="pair_hidden_64"),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(32, activation="relu", name="pair_hidden_32"),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(1, kernel_initializer="zeros" if zero_output else "glorot_uniform",
                               name="pair_score"),
        ], name="pair_scorer")

    def build(self, input_shape):
        self.projection.build(input_shape["home"])
        state_shape = (*input_shape["home"][:-1], WIDTH)
        overlap_shape = input_shape["cross_coplay"]
        active_shape = input_shape["home_weights"]
        attention_shapes = (state_shape, state_shape, overlap_shape, active_shape, active_shape)
        self.teammate.build(attention_shapes)
        self.opponent.build(attention_shapes)
        self.scorer.build((input_shape["home"][0], 4 * WIDTH))
        self.home_bias = self.add_weight(
            name="home_bias", shape=(), initializer=keras.initializers.Constant(self.initial_home_bias)
        )
        super().build(input_shape)

    @staticmethod
    def _paired_features(first, second):
        return ops.concatenate((first, second, first - second, first * second), axis=-1)

    def call(self, inputs, training=False, include_diagnostics=False):
        home_weights = inputs["home_weights"]
        away_weights = inputs["away_weights"]
        home_active, away_active = home_weights > 0, away_weights > 0
        home = self.projection(ops.where(ops.expand_dims(home_active, -1), inputs["home"], 0.0))
        away = self.projection(ops.where(ops.expand_dims(away_active, -1), inputs["away"], 0.0))
        home_team, home_team_details = self.teammate(
            (home, home, inputs["home_coplay"], home_active, home_active), training=training
        )
        away_team, away_team_details = self.teammate(
            (away, away, inputs["away_coplay"], away_active, away_active), training=training
        )
        # Both directions read the teammate states. Cross overlap is home-by-away.
        cross = inputs["cross_coplay"]
        home_opponent, home_opponent_details = self.opponent(
            (home_team, away_team, cross, home_active, away_active), training=training
        )
        away_opponent, away_opponent_details = self.opponent(
            (away_team, home_team, ops.transpose(cross, (0, 2, 1)), away_active, home_active),
            training=training,
        )
        home_pooled = ops.sum(home_opponent * ops.expand_dims(home_weights, -1), axis=1)
        away_pooled = ops.sum(away_opponent * ops.expand_dims(away_weights, -1), axis=1)
        if include_diagnostics:
            return {
                "home_teammate": home_team_details,
                "away_teammate": away_team_details,
                "home_opponent": home_opponent_details,
                "away_opponent": away_opponent_details,
                "home_pooled": home_pooled,
                "away_pooled": away_pooled,
            }

        forward = self.scorer(self._paired_features(home_pooled, away_pooled), training=training)
        reverse = self.scorer(self._paired_features(away_pooled, home_pooled), training=training)
        return forward - reverse + self.home_bias

    def get_config(self):
        return {
            **super().get_config(),
            "home_bias": self.initial_home_bias,
            "zero_output": self.zero_output,
        }


def _model_inputs(roster_width):
    inputs = roster_inputs(roster_width)
    inputs.update({
        name: keras.Input((roster_width, roster_width), name=name) for name in OVERLAP_INPUTS
    })
    return inputs


def build_coplay_attention(roster_width, home_bias):
    """Build scalar-logit fit and named-output export views with shared weights."""
    inputs = _model_inputs(roster_width)
    logit = CoplayBackbone(home_bias=home_bias, name="coplay_backbone")(inputs)
    fit = keras.Model(inputs, logit, name="fit_coplay_attention")
    export = keras.Model(inputs, {"logit": logit}, name="coplay_attention")
    return fit, export


def build_ridge_coplay_attention(roster_width, ridge_model):
    """Assign the fit offsets externally and compute them internally for export."""
    inputs = _model_inputs(roster_width)
    correction = CoplayBackbone(zero_output=True, name="coplay_backbone")(inputs)
    ridge_offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")([ridge_offset, correction])
    fit = keras.Model({**inputs, "ridge_offset": ridge_offset}, fit_logit, name="fit_ridge_coplay_attention")

    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    export = keras.Model(
        inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
        name="ridge_coplay_attention",
    )
    return fit, export


def inspect_attention(model, inputs):
    """Read per-direction attention and pooling from the saved model's backbone."""
    backbone = model.get_layer("coplay_backbone")
    return backbone({name: inputs[name] for name in ATTENTION_INPUTS}, training=False, include_diagnostics=True)
