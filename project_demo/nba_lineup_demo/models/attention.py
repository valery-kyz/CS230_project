"""Update each player's features using players who shared the court with them."""

from math import sqrt

import keras
from keras import ops


WIDTH = 32  # Number of features in each player vector
HEADS = 4  # Each head learns its own way to match and read players
HEAD_WIDTH = WIDTH // HEADS  # Eight features per head
DROPOUT = 0.10


def _masked_softmax(pair_logits, eligible_pairs):
    """Convert pair scores to attention weights separately for each player and head.

    pair_logits [games, heads, query_players, key_players] contains one score
    per player pair and head. eligible_pairs [games, query_players, key_players]
    marks pairs allowed to receive weight. The returned weights have the same
    shape as pair_logits. Each row sums to one if it has any eligible key players,
    or zero if it has none.
    """
    pair_mask_across_heads = ops.expand_dims(eligible_pairs, axis=1)

    # The row minimum lets us find the largest eligible score even when all scores
    # are negative, and gives an empty row a finite value.
    row_min_score = ops.min(pair_logits, axis=-1, keepdims=True)
    max_eligible_score = ops.max(
        ops.where(pair_mask_across_heads, pair_logits, row_min_score), axis=-1, keepdims=True
    )
    shifted_logits = (
        ops.where(pair_mask_across_heads, pair_logits, max_eligible_score) - max_eligible_score
    )
    unnormalized_weights = ops.where(pair_mask_across_heads, ops.exp(shifted_logits), 0.0)

    # Each eligible player gets a share of the row total. An empty row gives 0/0 → 0.
    row_weight_sum = ops.sum(unnormalized_weights, axis=-1, keepdims=True)
    return ops.divide_no_nan(unnormalized_weights, row_weight_sum)


@keras.saving.register_keras_serializable(package="nba_lineup_demo")
class CoplayAttentionBlock(keras.layers.Layer):
    """Let each query player read a weighted mix of other player features.

    Teammate attention reads from the same roster. 
    Opponent attention takes the teammate-updated vectors from both rosters and reads from the opposing team.
    """

    def __init__(self, normalize_score_inputs=False, **layer_options):
        """Create the layers and forward options such as name and dtype to Keras."""
        super().__init__(**layer_options)

        # Optional normalization before computing match scores.
        self.score_input_norm = (
            keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name="score_input_norm")
            if normalize_score_inputs else None
        )

        # Query, key and value projections.
        self.query_projection = keras.layers.Dense(WIDTH, name="query_projection")
        self.key_projection = keras.layers.Dense(WIDTH, name="key_projection")
        self.value_projection = keras.layers.Dense(WIDTH, name="value_projection")

        # Combine head outputs and apply dropout.
        self.output_projection = keras.layers.Dense(WIDTH, name="output_projection")
        self.weight_dropout = keras.layers.Dropout(DROPOUT)
        self.output_dropout = keras.layers.Dropout(DROPOUT)

        # First skip connection and layer normalization.
        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="attention_norm")

        # Feed-forward network and second skip connection.
        self.feed_forward = keras.Sequential([
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(WIDTH),
            keras.layers.Dropout(DROPOUT),
        ], name="feed_forward")

        self.feed_forward_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="feed_forward_norm")

    def build(self, input_shape):
        """Create the weights before the first forward pass.

        input_shape contains the five shapes from call, in the same order.
        The query projection uses players_to_update [games, query_players, 32].
        The key and value projections use players_to_read [games, key_players, 32].
        """
        players_to_update_shape, players_to_read_shape, *_ = input_shape

        if self.score_input_norm is not None:
            self.score_input_norm.build(players_to_update_shape)

        self.query_projection.build(players_to_update_shape)
        self.key_projection.build(players_to_read_shape)
        self.value_projection.build(players_to_read_shape)

        self.output_projection.build(players_to_update_shape)
        self.attention_norm.build(players_to_update_shape)
        self.feed_forward.build(players_to_update_shape)
        self.feed_forward_norm.build(players_to_update_shape)

        super().build(input_shape)

    def _split_heads(self, projected_player_vectors):
        """Split the features of a projected query, key, or value across four heads.

        Changes [games, players, 32] to [games, players, heads, features_per_head].
        The player axis can refer to either query players or key players.
        """
        batch_size, player_count, _ = ops.shape(projected_player_vectors)
        return ops.reshape(projected_player_vectors, (batch_size, player_count, HEADS, HEAD_WIDTH))

    def call(self, inputs, training=False, attention_override=None):
        """Add court context to each player vector.

        Query players receive updates. Key players supply features from the same
        or opposing roster. The input tensors are listed in order.

        - players_to_update [games, query_players, 32]
        - players_to_read [games, key_players, 32]
        - shared_court_seconds [games, query_players, key_players] gives seconds per pair.
        - query_player_active [games, query_players] and
          key_player_active [games, key_players] mark players with recorded minutes.

        Returns updated vectors [games, query_players, 32] and diagnostic tensors.
        """
        (
            players_to_update,
            players_to_read,
            shared_court_seconds,
            query_player_active,
            key_player_active,
        ) = inputs

        # Allow a pair only if both players were active and shared time on court.
        eligible_pairs = (
            (shared_court_seconds > 0)
            & ops.expand_dims(query_player_active, axis=2)
            & ops.expand_dims(key_player_active, axis=1)
        )

        # Sum time over key players and keep shape [games, query_players, 1].
        eligible_pair_seconds = ops.where(eligible_pairs, shared_court_seconds, 0.0)
        total_pair_seconds = ops.sum(eligible_pair_seconds, axis=-1, keepdims=True)

        # Log each pair's share of the query player's total overlap.
        log_overlap_prior = ops.log(ops.where(eligible_pairs, shared_court_seconds, 1.0))
        log_overlap_prior -= ops.log(ops.where(total_pair_seconds > 0, total_pair_seconds, 1.0))
        log_overlap_prior = ops.where(eligible_pairs, log_overlap_prior, 0.0)

        # Prepare query and key inputs for match scoring.
        query_inputs, key_inputs = players_to_update, players_to_read
        if self.score_input_norm is not None:
            query_inputs = self.score_input_norm(query_inputs)
            key_inputs = self.score_input_norm(key_inputs)

        # Queries have shape [games, query_players, heads, features_per_head].
        # Keys and values have shape [games, key_players, heads, features_per_head].
        queries = self._split_heads(self.query_projection(query_inputs))
        keys = self._split_heads(self.key_projection(key_inputs))
        values = self._split_heads(self.value_projection(players_to_read))

        # Combine learned match scores with the shared-time prior.
        player_pair_scores = ops.einsum("bqhd,bkhd->bhqk", queries, keys) / sqrt(HEAD_WIDTH)
        # Weight is proportional to overlap * exp(dot). Given equal learned scores,
        # a player with twice the shared time receives twice the attention weight.
        attention_weights = _masked_softmax(
            player_pair_scores + ops.expand_dims(log_overlap_prior, axis=1), eligible_pairs
        )

        if attention_override is not None:
            # Inference interventions supply a normalized, masked distribution for this call.
            attention_weights = ops.cast(attention_override, attention_weights.dtype)

        # Read player features using the attention weights.
        attention_weights_after_dropout = self.weight_dropout(attention_weights, training=training)
        per_head_updates = ops.einsum("bhqk,bkhd->bqhd", attention_weights_after_dropout, values)
        batch_size, query_player_count, _ = ops.shape(players_to_update)

        # Join the heads into [games, query_players, 32], then project the result.
        player_updates = self.output_projection(
            ops.reshape(per_head_updates, (batch_size, query_player_count, WIDTH))
        )
        player_updates = self.output_dropout(player_updates, training=training)

        # Add the attention update through the first skip connection.
        updated_players = self.attention_norm(players_to_update + player_updates)

        # Feed-forward network and second skip connection.
        updated_players = self.feed_forward_norm(
            updated_players + self.feed_forward(updated_players, training=training)
        )

        # Clear inactive or padded player slots.
        updated_players = ops.where(ops.expand_dims(query_player_active, axis=-1), updated_players, 0.0)

        diagnostics = {
            # Scores before the time adjustment [games, heads, query_players, key_players].
            "scaled_dot_products": player_pair_scores,
            # Time adjustment shared across heads [games, query_players, key_players].
            "log_overlap_prior": log_overlap_prior,
            # Weights before dropout [games, heads, query_players, key_players].
            "attention_weights": attention_weights,
            # Eligible pairs [games, query_players, key_players].
            "pair_mask": eligible_pairs,
        }
        return updated_players, diagnostics

    def get_config(self):
        return {
            **super().get_config(),
            "normalize_score_inputs": self.score_input_norm is not None,
        }
