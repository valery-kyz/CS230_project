"""Opponent interaction, sharing the block in both attention directions."""
import keras

from .attention_block import AttentionBlock


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class CrossAttention(keras.layers.Layer):
    def __init__(self, embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.block = AttentionBlock(embedding_dim, attention_heads,
                                    ffn_hidden_dim, dropout)

    def build(self, input_shape):
        self.block.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        players, opponents = inputs
        return self.block([players, opponents], training=training)

    def get_config(self):
        return dict(super().get_config(), embedding_dim=self.block.embedding_dim,
                    attention_heads=self.block.attention_heads,
                    ffn_hidden_dim=self.block.ffn_hidden_dim,
                    dropout=self.block.dropout_rate)
