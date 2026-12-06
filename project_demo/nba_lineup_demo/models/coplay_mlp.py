"""Standalone co-play MLP pooled by shared court time."""

import keras
from keras import ops

from .attention import DROPOUT, WIDTH
from .coplay import CoplayBackbone


PAIR_HIDDEN_WIDTH = 43
CHANNEL_GROUPS = 4
CHANNEL_GROUP_WIDTH = WIDTH // CHANNEL_GROUPS


@keras.saving.register_keras_serializable(package="whole_game_teammate_pair_mlp", name="TimeWeightedPairMessages")
class TimeWeightedPairInteractions(keras.layers.Layer):
    """Learn teammate or opponent interactions and pool them by shared court time."""

    def __init__(self, **layer_options):
        super().__init__(**layer_options)

        # Pair MLP: 64 input features, 43 hidden features, 32 output features.
        self.pair_hidden = keras.layers.Dense(PAIR_HIDDEN_WIDTH, name="pair_hidden")
        self.pair_projection = keras.layers.Dense(WIDTH, name="pair_projection")

        # Shared-time pooling and interaction dropout.
        self.weight_dropout = keras.layers.Dropout(DROPOUT)
        self.output_dropout = keras.layers.Dropout(DROPOUT)

        # First skip connection and layer normalization.
        self.interaction_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="interaction_norm")

        # Feed-forward network and second skip connection.
        self.feed_forward = keras.Sequential([
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(WIDTH),
            keras.layers.Dropout(DROPOUT),
        ], name="feed_forward")

        self.feed_forward_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="feed_forward_norm")

        # Preserve the original attribute paths used by the saved Keras weights.
        self.message_projection = self.pair_projection
        self.attention_norm = self.interaction_norm

    def build(self, input_shape):
        players_to_update_shape = input_shape[0]

        self.pair_hidden.build((None, 2 * WIDTH))
        self.pair_projection.build((None, PAIR_HIDDEN_WIDTH))

        self.interaction_norm.build(players_to_update_shape)
        self.feed_forward.build(players_to_update_shape)
        self.feed_forward_norm.build(players_to_update_shape)

        super().build(input_shape)

    def call(self, inputs, training=False):
        (
            players_to_update,
            players_to_read,
            shared_court_seconds,
            update_player_active,
            read_player_active,
        ) = inputs

        # Mask inactive players and pairs with no shared court time.
        eligible_pairs = (
            (shared_court_seconds > 0)
            & ops.expand_dims(update_player_active, axis=2)
            & ops.expand_dims(read_player_active, axis=1)
        )

        # Normalize shared court time across each player's eligible pairs.
        eligible_pair_seconds = ops.where(eligible_pairs, shared_court_seconds, 0.0)
        total_pair_seconds = ops.sum(eligible_pair_seconds, axis=-1, keepdims=True)
        shared_time_weights = ops.divide_no_nan(eligible_pair_seconds, total_pair_seconds)

        # Pair features (64 → 43, ReLU). Split the first dense layer so each
        # player's contribution is computed once.
        player_kernel, other_player_kernel = ops.split(self.pair_hidden.kernel, 2, axis=0)
        player_features = ops.matmul(players_to_update, player_kernel) + self.pair_hidden.bias
        other_player_features = ops.matmul(players_to_read, other_player_kernel)

        pair_interaction_features = ops.relu(
            ops.expand_dims(player_features, axis=2) + ops.expand_dims(other_player_features, axis=1)
        )

        # Pool pair features by shared court time.
        grouped_time_weights = ops.repeat(ops.expand_dims(shared_time_weights, axis=1), CHANNEL_GROUPS, axis=1)
        grouped_time_weights = self.weight_dropout(grouped_time_weights, training=training)
        time_weighted_pair_features = ops.einsum(
            "bhqk,bqkf->bqhf", grouped_time_weights, pair_interaction_features
        )

        # Project the pooled features from 43 to 32.
        interaction_kernel = ops.reshape(
            self.pair_projection.kernel, (PAIR_HIDDEN_WIDTH, CHANNEL_GROUPS, CHANNEL_GROUP_WIDTH)
        )
        interaction_bias = ops.reshape(self.pair_projection.bias, (CHANNEL_GROUPS, CHANNEL_GROUP_WIDTH))
        player_weight_totals = ops.transpose(ops.sum(grouped_time_weights, axis=-1), (0, 2, 1))
        player_interaction_updates = ops.einsum("bqhf,fhc->bqhc", time_weighted_pair_features, interaction_kernel)
        player_interaction_updates += ops.expand_dims(player_weight_totals, axis=-1) * interaction_bias

        batch_size, player_count, _ = ops.shape(players_to_update)
        player_interaction_updates = ops.reshape(player_interaction_updates, (batch_size, player_count, WIDTH))

        # Add the interaction update through the first skip connection.
        updated_players = self.interaction_norm(
            players_to_update + self.output_dropout(player_interaction_updates, training=training)
        )

        # Feed-forward network and second skip connection.
        updated_players = self.feed_forward_norm(
            updated_players + self.feed_forward(updated_players, training=training)
        )

        # Clear inactive or padded player slots.
        updated_players = ops.where(ops.expand_dims(update_player_active, axis=-1), updated_players, 0.0)

        return updated_players, {"pair_mask": eligible_pairs, "overlap_weights": shared_time_weights}


@keras.saving.register_keras_serializable(package="whole_game_teammate_pair_mlp")
class BothPairMLPBackbone(CoplayBackbone):
    """Use time-weighted pair MLPs for both teammate and opponent interactions."""

    def __init__(self, **layer_options):
        super().__init__(**layer_options)
        self.teammate = TimeWeightedPairInteractions(name="teammate_pair_interactions")
        self.opponent = TimeWeightedPairInteractions(name="opponent_pair_interactions")
