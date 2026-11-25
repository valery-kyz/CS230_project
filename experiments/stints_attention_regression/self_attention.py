"""Teammate interaction, sharing the complete block between the two teams."""
import keras

from .attention_block import AttentionBlock


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class SelfAttention(keras.layers.Layer):
    def __init__(self, embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.block = AttentionBlock(embedding_dim, attention_heads,
                                    ffn_hidden_dim, dropout)

    def build(self, input_shape):
        self.block.build([input_shape, input_shape])
        super().build(input_shape)

    def call(self, players, training=None):
        return self.block([players, players], training=training)

    def get_config(self):
        return dict(super().get_config(), embedding_dim=self.block.embedding_dim,
                    attention_heads=self.block.attention_heads,
                    ffn_hidden_dim=self.block.ffn_hidden_dim,
                    dropout=self.block.dropout_rate)
