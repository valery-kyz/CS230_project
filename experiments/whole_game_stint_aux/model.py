"""Attach a stint supervision head to the shared player projection."""

import keras
import numpy as np
from keras import ops


class StintPairRates(keras.layers.Layer):
    """Score unordered roster pairs once and sum the ten pairs in a lineup."""

    def __init__(self, roster_width):
        super().__init__(name="stint_pair_rates")
        left, right = np.triu_indices(roster_width, k=1)
        self.pair_left = left.astype(np.int32)
        self.pair_right = right.astype(np.int32)

        # Use a zero-valued sentinel for the repeated slots in a padded stint.
        pair_lookup = np.full((roster_width, roster_width), len(left), dtype=np.int32)
        pair_lookup[left, right] = pair_lookup[right, left] = np.arange(len(left))
        self.pair_lookup = pair_lookup.reshape(-1)
        self.roster_width = roster_width
        lineup_left, lineup_right = np.triu_indices(5, k=1)
        self.lineup_left = lineup_left.astype(np.int32)
        self.lineup_right = lineup_right.astype(np.int32)

        self.profile_norm = keras.layers.LayerNormalization(center=False, scale=False)
        self.hidden = keras.layers.Dense(32, activation="relu")
        self.score = keras.layers.Dense(1, use_bias=False, kernel_initializer="zeros")

    def call(self, inputs):
        profiles, lineup = inputs
        profiles = self.profile_norm(profiles)
        left = ops.take(profiles, self.pair_left, axis=1)
        right = ops.take(profiles, self.pair_right, axis=1)
        pair_features = ops.concatenate((left + right, ops.abs(left - right)), axis=-1)
        scores = ops.squeeze(self.score(self.hidden(pair_features)), axis=-1)
        scores = ops.concatenate((scores, ops.zeros_like(scores[:, :1])), axis=1)

        slot_a = ops.take(lineup, self.lineup_left, axis=-1)
        slot_b = ops.take(lineup, self.lineup_right, axis=-1)
        pair_ids = ops.take(self.pair_lookup, slot_a * self.roster_width + slot_b)
        shape = ops.shape(pair_ids)
        indices = ops.reshape(pair_ids, (shape[0], -1))
        selected = ops.take_along_axis(scores, indices, axis=1)
        return ops.sum(ops.reshape(selected, shape), axis=-1)


def build_auxiliary_fit(fit, roster_width):
    """Build a training graph sharing the game model's projection and win logit."""
    game_inputs = fit.input
    projection = fit.get_layer("coplay_backbone").projection
    home_lineup = keras.Input((None, 5), dtype="int32", name="home_lineup")
    away_lineup = keras.Input((None, 5), dtype="int32", name="away_lineup")

    pair_rates = StintPairRates(roster_width)
    home_rate = pair_rates((projection(game_inputs["home"]), home_lineup))
    away_rate = pair_rates((projection(game_inputs["away"]), away_lineup))
    return keras.Model(
        {**game_inputs, "home_lineup": home_lineup, "away_lineup": away_lineup},
        {"win_logit": fit.output, "residual_rate": home_rate - away_rate},
        name="fit_ridge_coplay_stint_aux",
    )
