"""Update each player's features using players who shared the court with them."""

from math import isfinite, sqrt

import keras
from keras import ops


WIDTH = 32  # Number of features in each player vector
HEADS = 4  # Each head learns its own way to match and read players
HEAD_WIDTH = WIDTH // HEADS  # Eight features per head
DROPOUT = 0.10 

def _masked_softmax(pair_logits, eligible_pairs):
    """Convert pair scores to attention weights separately for each player and head.

    pair_logits [B, H, Q, K] contains one unnormalized score per player pair and head.
    eligible_pairs [B, Q, K] is True for pairs allowed to receive weight.
    Returns weights [B, H, Q, K]. Each row sums to one if any key is eligible,
    or zero if the query player has no eligible keys.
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

    def __init__(self, normalize_score_inputs=False, overlap_weight_fraction=0.0, qk_l2=0.0, **layer_options):
        """Create the layers and forward options such as name and dtype to Keras."""
        super().__init__(**layer_options)
        self.overlap_weight_fraction = float(overlap_weight_fraction)
        if not 0.0 <= self.overlap_weight_fraction <= 1.0:
            raise ValueError("overlap_weight_fraction must be between 0 and 1")
        self.qk_l2 = float(qk_l2)
        if not isfinite(self.qk_l2) or self.qk_l2 < 0:
            raise ValueError("Query/key L2 coefficient must be finite and nonnegative")
        self.score_input_norm = (
            keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name="score_input_norm")
            if normalize_score_inputs else None
        )

        penalty = keras.regularizers.L2(self.qk_l2) if self.qk_l2 else None
        self.query_projection = keras.layers.Dense(WIDTH, kernel_regularizer=penalty, name="query_projection")
        self.key_projection = keras.layers.Dense(WIDTH, kernel_regularizer=penalty, name="key_projection")
        self.value_projection = keras.layers.Dense(WIDTH, name="value_projection")

        self.output_projection = keras.layers.Dense(WIDTH, name="output_projection")
        self.weight_dropout = keras.layers.Dropout(DROPOUT)
        self.output_dropout = keras.layers.Dropout(DROPOUT)

        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="attention_norm")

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
        The projections use the feature widths of players_to_update [B, Q, 32]
        and players_to_read [B, K, 32].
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

        projected_player_vectors has shape [B, players, 32], where players is Q or K.
        Returns [B, players, 4, 8], giving each head eight features per player.
        """
        batch_size, player_count, _ = ops.shape(projected_player_vectors)
        return ops.reshape(projected_player_vectors, (batch_size, player_count, HEADS, HEAD_WIDTH))

    def call(self, inputs, training=False, attention_override=None):
        """ players_to_update [B, Q, 32] features of each query player
            players_to_read [B, K, 32] teammate or opponent vectors, the keys and values
            shared_court_seconds [B, Q, K] time each pair played together/against each other
            query_player_active [B, Q] and key_player_active [B, K] flag slots for players with recorded playing time

        Returns updated player vectors [B, Q, 32] and a dictionary
        with the learned scores, time adjustment, attention weights, and pair mask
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
        eligible_pair_seconds = ops.where(eligible_pairs, shared_court_seconds, 0.0)
        total_pair_seconds = ops.sum(eligible_pair_seconds, axis=-1, keepdims=True)  # [B, Q, 1]
        # Log each pair's share of the query player's total overlap.
        log_overlap_prior = ops.log(ops.where(eligible_pairs, shared_court_seconds, 1.0))
        log_overlap_prior -= ops.log(ops.where(total_pair_seconds > 0, total_pair_seconds, 1.0))
        log_overlap_prior = ops.where(eligible_pairs, log_overlap_prior, 0.0)

        query_inputs, key_inputs = players_to_update, players_to_read
        if self.score_input_norm is not None:
            query_inputs = self.score_input_norm(query_inputs)
            key_inputs = self.score_input_norm(key_inputs)
        queries = self._split_heads(self.query_projection(query_inputs))  # [B, Q, H, D]
        keys = self._split_heads(self.key_projection(key_inputs))  # [B, K, H, D]
        values = self._split_heads(self.value_projection(players_to_read))  # [B, K, H, D]

        player_pair_scores = ops.einsum("bqhd,bkhd->bhqk", queries, keys) / sqrt(HEAD_WIDTH)
        # Weight is proportional to overlap * exp(dot). Given equal learned scores,
        # a player with twice the shared time receives twice the attention weight.
        attention_weights = _masked_softmax(
            player_pair_scores + ops.expand_dims(log_overlap_prior, axis=1), eligible_pairs
        )
        if self.overlap_weight_fraction:
            overlap_share = ops.divide_no_nan(eligible_pair_seconds, total_pair_seconds)
            attention_weights = (
                (1.0 - self.overlap_weight_fraction) * attention_weights
                + self.overlap_weight_fraction * ops.expand_dims(overlap_share, axis=1)
            )
        if attention_override is not None:
            # Inference interventions supply a normalized, masked distribution for this call.
            attention_weights = ops.cast(attention_override, attention_weights.dtype)

        attention_weights_after_dropout = self.weight_dropout(attention_weights, training=training)

        per_head_updates = ops.einsum("bhqk,bkhd->bqhd", attention_weights_after_dropout, values)
        batch_size, query_player_count, _ = ops.shape(players_to_update)
        # Join the heads into [B, Q, 32], then apply the learned output projection.
        player_updates = self.output_projection(
            ops.reshape(per_head_updates, (batch_size, query_player_count, WIDTH))
        )
        player_updates = self.output_dropout(player_updates, training=training)

        updated_players = self.attention_norm(players_to_update + player_updates)

        updated_players = self.feed_forward_norm(
            updated_players + self.feed_forward(updated_players, training=training)
        )

        updated_players = ops.where(ops.expand_dims(query_player_active, axis=-1), updated_players, 0.0)
        diagnostics = {
            "scaled_dot_products": player_pair_scores,  # [B, H, Q, K] before the time adjustment
            "log_overlap_prior": log_overlap_prior,  # [B, Q, K] shared across heads
            "attention_weights": attention_weights,  # [B, H, Q, K] before dropout
            "pair_mask": eligible_pairs,  # [B, Q, K] eligible query-key pair
        }
        return updated_players, diagnostics

    def get_config(self):
        return {**super().get_config(), "normalize_score_inputs": self.score_input_norm is not None,
                "overlap_weight_fraction": self.overlap_weight_fraction, "qk_l2": self.qk_l2}
