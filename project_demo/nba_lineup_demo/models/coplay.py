"""Shared co-play backbone and the standalone and ridge-correction builders."""

from math import isfinite

import keras
from keras import ops

from .attention import WIDTH, CoplayAttentionBlock
from .ridge import CORE_INPUTS, roster_inputs


OVERLAP_INPUTS = ("home_coplay", "away_coplay", "cross_coplay")
ATTENTION_INPUTS = CORE_INPUTS + OVERLAP_INPUTS
SCORER_DROPOUT = 0.25


def _mean_teammate_row_l2(home, away):
    """Mean sum of squared pre-dropout weights across heads and rows with a choice."""
    masks = ops.concatenate([home["pair_mask"], away["pair_mask"]], axis=0)
    weights = ops.concatenate([home["attention_weights"], away["attention_weights"]], axis=0)

    # Regularize only rows with multiple eligible teammates.
    rows = ops.sum(ops.cast(masks, "int32"), axis=-1) >= 2
    row_l2 = ops.mean(ops.sum(ops.square(weights), axis=-1), axis=1)
    return ops.divide_no_nan(ops.sum(ops.where(rows, row_l2, 0.0)), ops.sum(ops.cast(rows, row_l2.dtype)))


@keras.saving.register_keras_serializable(package="nba_lineup_demo")
class CoplayBackbone(keras.layers.Layer):
    """Project both rosters, attend in two stages, and score their difference."""

    # Experimental backbones that construct their own layers also share this forward pass.
    teammate_row_l2 = 0.0

    def __init__(self, home_bias=0.0, zero_output=False, normalize_teammate_score_inputs=False,
                 scorer_dropout=SCORER_DROPOUT, teammate_row_l2=0.0, **layer_options):
        super().__init__(**layer_options)

        # Model settings and optional training regularization.
        self.initial_home_bias = float(home_bias)
        self.zero_output = bool(zero_output)
        self.normalize_teammate_score_inputs = bool(normalize_teammate_score_inputs)
        self.teammate_row_l2 = float(teammate_row_l2)
        if not isfinite(self.teammate_row_l2) or self.teammate_row_l2 < 0:
            raise ValueError("Teammate row L2 coefficient must be finite and nonnegative")
        self.scorer_dropout = float(scorer_dropout)
        if not 0 <= self.scorer_dropout < 1:
            raise ValueError("Scorer dropout must be at least zero and less than one")

        # Shared projection followed by teammate and opponent interactions.
        self.projection = keras.layers.Dense(WIDTH, name="player_projection")
        self.teammate = CoplayAttentionBlock(
            normalize_score_inputs=self.normalize_teammate_score_inputs,
            name="teammate_attention",
        )
        self.opponent = CoplayAttentionBlock(name="opponent_attention")

        # Shared scorer for both team orders.
        self.scorer = keras.Sequential([
            keras.layers.Dense(64, activation="relu", name="pair_hidden_64"),
            keras.layers.Dropout(self.scorer_dropout),
            keras.layers.Dense(32, activation="relu", name="pair_hidden_32"),
            keras.layers.Dropout(self.scorer_dropout),
            keras.layers.Dense(1, kernel_initializer="zeros" if zero_output else "glorot_uniform",
                               name="pair_score"),
        ], name="pair_scorer")

    def build(self, input_shape):
        self.projection.build(input_shape["home"])

        # Both interaction stages use the same input shapes.
        player_vectors_shape = (*input_shape["home"][:-1], WIDTH)
        court_overlap_shape = input_shape["cross_coplay"]
        active_player_mask_shape = input_shape["home_weights"]

        attention_input_shapes = (
            player_vectors_shape, player_vectors_shape, court_overlap_shape,
            active_player_mask_shape, active_player_mask_shape,
        )

        self.teammate.build(attention_input_shapes)
        self.opponent.build(attention_input_shapes)

        self.scorer.build((input_shape["home"][0], 4 * WIDTH))

        self.home_bias = self.add_weight(
            name="home_bias", shape=(), initializer=keras.initializers.Constant(self.initial_home_bias)
        )
        super().build(input_shape)

    @staticmethod
    def _paired_features(team_summary, opponent_summary):
        return ops.concatenate(
            (team_summary, opponent_summary, team_summary - opponent_summary,
             team_summary * opponent_summary),
            axis=-1,
        )

    def call(self, inputs, training=False, include_diagnostics=False, attention_overrides=None):
        options = {direction: {"attention_override": weights}
                   for direction, weights in (attention_overrides or {}).items()}

        # Identify active player slots from their minute shares.
        home_minute_shares = inputs["home_weights"]
        away_minute_shares = inputs["away_weights"]

        home_active_mask = home_minute_shares > 0
        away_active_mask = away_minute_shares > 0

        # Project both rosters into 32-dimensional player vectors.
        home_profile_embeddings = self.projection(
            ops.where(ops.expand_dims(home_active_mask, -1), inputs["home"], 0.0)
        )

        away_profile_embeddings = self.projection(
            ops.where(ops.expand_dims(away_active_mask, -1), inputs["away"], 0.0)
        )

        # Update each roster using its teammate interactions.
        home_teammate_seconds = inputs["home_coplay"]
        away_teammate_seconds = inputs["away_coplay"]

        home_players_with_teammate_context, home_teammate_diagnostics = self.teammate(
            (home_profile_embeddings, home_profile_embeddings, home_teammate_seconds,
             home_active_mask, home_active_mask),
            training=training, **options.get("home_teammate", {}),
        )

        away_players_with_teammate_context, away_teammate_diagnostics = self.teammate(
            (away_profile_embeddings, away_profile_embeddings, away_teammate_seconds,
             away_active_mask, away_active_mask),
            training=training, **options.get("away_teammate", {}),
        )

        # Optional penalty for concentrated teammate attention.
        if self.teammate_row_l2:
            concentration = _mean_teammate_row_l2(home_teammate_diagnostics, away_teammate_diagnostics)
            self.add_loss(self.teammate_row_l2 * concentration)

        # Both directions read the teammate-updated vectors. Overlap rows index home players.
        home_vs_away_seconds = inputs["cross_coplay"]
        away_vs_home_seconds = ops.transpose(home_vs_away_seconds, (0, 2, 1))

        home_matchup_vectors, home_opponent_diagnostics = self.opponent(
            (home_players_with_teammate_context, away_players_with_teammate_context,
             home_vs_away_seconds, home_active_mask, away_active_mask),
            training=training, **options.get("home_opponent", {}),
        )

        away_matchup_vectors, away_opponent_diagnostics = self.opponent(
            (away_players_with_teammate_context, home_players_with_teammate_context,
             away_vs_home_seconds, away_active_mask, home_active_mask),
            training=training, **options.get("away_opponent", {}),
        )

        # Pool each roster by player-minute shares.
        home_team_summary = ops.sum(home_matchup_vectors * ops.expand_dims(home_minute_shares, -1), axis=1)
        away_team_summary = ops.sum(away_matchup_vectors * ops.expand_dims(away_minute_shares, -1), axis=1)

        if include_diagnostics:
            return {
                "home_teammate": home_teammate_diagnostics,
                "away_teammate": away_teammate_diagnostics,
                "home_opponent": home_opponent_diagnostics,
                "away_opponent": away_opponent_diagnostics,
                "home_pooled": home_team_summary,
                "away_pooled": away_team_summary,
            }

        # Score the matchup in both team orders.
        home_vs_away_score = self.scorer(
            self._paired_features(home_team_summary, away_team_summary), training=training
        )
        away_vs_home_score = self.scorer(
            self._paired_features(away_team_summary, home_team_summary), training=training
        )
        return home_vs_away_score - away_vs_home_score + self.home_bias

    def get_config(self):
        return {
            **super().get_config(),
            "home_bias": self.initial_home_bias,
            "zero_output": self.zero_output,
            "normalize_teammate_score_inputs": self.normalize_teammate_score_inputs,
            "scorer_dropout": self.scorer_dropout,
            "teammate_row_l2": self.teammate_row_l2,
        }

    @classmethod
    def from_config(cls, config):
        """Load shipped checkpoints that recorded disabled experiment options."""
        config = config.copy()
        overlap_fraction = config.pop("teammate_overlap_fraction", 0.0)
        query_key_l2 = config.pop("teammate_qk_l2", 0.0)
        if overlap_fraction != 0.0 or query_key_l2 != 0.0:
            raise ValueError("This checkpoint requires the archived attention experiment code")
        return super().from_config(config)


def _model_inputs(roster_width):
    inputs = roster_inputs(roster_width)
    inputs.update({
        name: keras.Input((roster_width, roster_width), name=name) for name in OVERLAP_INPUTS
    })
    return inputs


def build_coplay_attention(roster_width, home_bias):
    """Build scalar-logit fit and named-output export views with shared weights."""
    inputs = _model_inputs(roster_width)

    home_win_logit = CoplayBackbone(home_bias=home_bias, name="coplay_backbone")(inputs)

    training_model = keras.Model(inputs, home_win_logit, name="fit_coplay_attention")
    inference_model = keras.Model(inputs, {"logit": home_win_logit}, name="coplay_attention")

    return training_model, inference_model


def build_ridge_coplay_attention(roster_width, ridge_model, *, normalize_teammate_score_inputs=False,
                                scorer_dropout=SCORER_DROPOUT, teammate_row_l2=0.0):
    """Assign the fit offsets externally and compute them internally for export."""
    inputs = _model_inputs(roster_width)

    # Learn a correction that initially contributes zero.
    attention_correction_logit = CoplayBackbone(
        zero_output=True, normalize_teammate_score_inputs=normalize_teammate_score_inputs,
        scorer_dropout=scorer_dropout, teammate_row_l2=teammate_row_l2, name="coplay_backbone",
    )(inputs)

    # Train with supplied Ridge logits.
    supplied_ridge_logit = keras.Input((1,), name="ridge_offset", dtype="float64")

    training_home_win_logit = keras.layers.Add(name="fit_total_logit", dtype="float64")(
        [supplied_ridge_logit, attention_correction_logit]
    )

    training_model = keras.Model(
        {**inputs, "ridge_offset": supplied_ridge_logit}, training_home_win_logit,
        name="fit_ridge_coplay_attention",
    )

    # Export the frozen Ridge model and learned correction together.
    ridge_home_win_logit = ridge_model({name: inputs[name] for name in CORE_INPUTS})["logit"]

    home_win_logit = keras.layers.Add(name="total_logit", dtype="float64")(
        [ridge_home_win_logit, attention_correction_logit]
    )

    inference_model = keras.Model(
        inputs, {
            "base_logit": ridge_home_win_logit,
            "correction_logit": attention_correction_logit,
            "total_logit": home_win_logit,
        },
        name="ridge_coplay_attention",
    )
    return training_model, inference_model


def inspect_attention(model, inputs):
    """Read per-direction attention and pooling from the saved model's backbone."""
    backbone = model.get_layer("coplay_backbone")
    return backbone({name: inputs[name] for name in ATTENTION_INPUTS}, training=False, include_diagnostics=True)
