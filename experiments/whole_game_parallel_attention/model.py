"""Run teammate and opponent attention independently on the projected profiles."""

import keras
from keras import ops

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, CoplayBackbone, _model_inputs
from nba_lineup_demo.models.ridge import CORE_INPUTS


@keras.saving.register_keras_serializable(package="whole_game_parallel_attention")
class ParallelAttentionBackbone(CoplayBackbone):
    """Change how the two trainable attention blocks route and merge states."""

    def call(self, inputs, training=False, include_diagnostics=False):
        home_weights, away_weights = inputs["home_weights"], inputs["away_weights"]
        home_active, away_active = home_weights > 0, away_weights > 0
        home = self.projection(ops.where(ops.expand_dims(home_active, -1), inputs["home"], 0.0))
        away = self.projection(ops.where(ops.expand_dims(away_active, -1), inputs["away"], 0.0))
        home_team, home_team_details = self.teammate(
            (home, home, inputs["home_coplay"], home_active, home_active), training=training
        )
        away_team, away_team_details = self.teammate(
            (away, away, inputs["away_coplay"], away_active, away_active), training=training
        )

        # Opponent attention reads the projected profiles used by the teammate branch.
        cross = inputs["cross_coplay"]
        home_opponent, home_opponent_details = self.opponent(
            (home, away, cross, home_active, away_active), training=training
        )
        away_opponent, away_opponent_details = self.opponent(
            (away, home, ops.transpose(cross, (0, 2, 1)), away_active, home_active),
            training=training,
        )
        home_merged = 0.5 * (home_team + home_opponent)
        away_merged = 0.5 * (away_team + away_opponent)
        home_pooled = ops.sum(home_merged * ops.expand_dims(home_weights, -1), axis=1)
        away_pooled = ops.sum(away_merged * ops.expand_dims(away_weights, -1), axis=1)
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


def build_parallel_attention(roster_width, home_bias=0.0, ridge_model=None):
    """Return a logit model for fitting and a named-output model for export."""
    inputs = _model_inputs(roster_width)
    if ridge_model is None:
        logit = ParallelAttentionBackbone(home_bias=home_bias, name="coplay_backbone")(inputs)
        fit = keras.Model(inputs, logit, name="fit_parallel_attention")
        export = keras.Model(inputs, {"logit": logit}, name="parallel_attention")
        return fit, export

    correction = ParallelAttentionBackbone(zero_output=True, name="coplay_backbone")(inputs)
    ridge_offset = keras.Input((1,), name="ridge_offset", dtype="float64")
    fit_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")([ridge_offset, correction])
    fit = keras.Model({**inputs, "ridge_offset": ridge_offset}, fit_logit, name="fit_ridge_parallel_attention")

    base = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]
    total = keras.layers.Add(name="total_logit", dtype="float64")([base, correction])
    export = keras.Model(
        inputs, {"base_logit": base, "correction_logit": correction, "total_logit": total},
        name="ridge_parallel_attention",
    )
    return fit, export
