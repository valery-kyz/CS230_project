"""Whole-game attention that routes information across teams only."""

import keras
from keras import ops

from nba_lineup_demo.models.attention import WIDTH, CoplayAttentionBlock
from nba_lineup_demo.models.ridge import CORE_INPUTS, roster_inputs


ATTENTION_INPUTS = CORE_INPUTS + ("cross_coplay",)


@keras.saving.register_keras_serializable(package="whole_game_opponent_only")
class OpponentOnlyBackbone(keras.layers.Layer):
    """Project the rosters, share one opponent block, and score their difference."""

    def __init__(self, home_bias=0.0, zero_output=False, **kwargs):
        super().__init__(**kwargs)
        self.initial_home_bias = float(home_bias)
        self.zero_output = bool(zero_output)
        self.projection = keras.layers.Dense(WIDTH, name="player_projection")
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
        active_shape = input_shape["home_weights"]
        self.opponent.build((state_shape, state_shape, input_shape["cross_coplay"],
                             active_shape, active_shape))
        self.scorer.build((input_shape["home"][0], 4 * WIDTH))
        self.home_bias = self.add_weight(
            name="home_bias", shape=(), initializer=keras.initializers.Constant(self.initial_home_bias)
        )
        super().build(input_shape)

    def _score_pair(self, first, second, training):
        features = ops.concatenate((first, second, first - second, first * second), axis=-1)
        return self.scorer(features, training=training)

    def call(self, inputs, training=False):
        home_weights, away_weights = inputs["home_weights"], inputs["away_weights"]
        home_active, away_active = home_weights > 0, away_weights > 0
        home = self.projection(ops.where(ops.expand_dims(home_active, -1), inputs["home"], 0.0))
        away = self.projection(ops.where(ops.expand_dims(away_active, -1), inputs["away"], 0.0))

        cross = inputs["cross_coplay"]
        home_opponent, _ = self.opponent((home, away, cross, home_active, away_active), training=training)
        away_opponent, _ = self.opponent(
            (away, home, ops.transpose(cross, (0, 2, 1)), away_active, home_active),
            training=training,
        )
        home_pooled = ops.sum(home_opponent * ops.expand_dims(home_weights, -1), axis=1)
        away_pooled = ops.sum(away_opponent * ops.expand_dims(away_weights, -1), axis=1)
        return (self._score_pair(home_pooled, away_pooled, training)
                - self._score_pair(away_pooled, home_pooled, training) + self.home_bias)

    def get_config(self):
        return {
            **super().get_config(),
            "home_bias": self.initial_home_bias,
            "zero_output": self.zero_output,
        }


def build_opponent_only(roster_width, home_bias=0.0, ridge_model=None):
    """Return a logit model for fitting and a named-output model for export."""
    inputs = roster_inputs(roster_width)
    inputs["cross_coplay"] = keras.Input((roster_width, roster_width), name="cross_coplay")

    if ridge_model is None:
        logit = OpponentOnlyBackbone(home_bias=home_bias, name="opponent_only_backbone")(inputs)
        fit = keras.Model(inputs, logit, name="fit_opponent_only_attention")
        export = keras.Model(inputs, {"logit": logit}, name="opponent_only_attention")
        return fit, export

    correction = OpponentOnlyBackbone(zero_output=True, name="opponent_only_backbone")(inputs)
    ridge_offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")([ridge_offset, correction])
    fit = keras.Model({**inputs, "ridge_offset": ridge_offset}, fit_logit, name="fit_ridge_opponent_only_attention")

    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    export = keras.Model(
        inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
        name="ridge_opponent_only_attention",
    )
    return fit, export
