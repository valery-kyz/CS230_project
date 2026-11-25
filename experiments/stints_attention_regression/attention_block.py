"""Reusable post-normalization attention and feed-forward residual block."""
import keras


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class AttentionBlock(keras.layers.Layer):
    def __init__(self, embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.attention_heads = attention_heads
        self.ffn_hidden_dim = ffn_hidden_dim
        self.dropout_rate = dropout
        self.attention = keras.layers.MultiHeadAttention(
            num_heads=attention_heads, key_dim=embedding_dim // attention_heads,
            dropout=dropout, name="attention")
        self.attention_dropout = keras.layers.Dropout(dropout)
        self.attention_norm = keras.layers.LayerNormalization(epsilon=1e-5)
        self.ffn = keras.Sequential([
            keras.layers.Dense(ffn_hidden_dim, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(embedding_dim),
            keras.layers.Dropout(dropout),
        ], name="feed_forward")
        self.ffn_norm = keras.layers.LayerNormalization(epsilon=1e-5)

    def build(self, input_shape):
        query_shape, context_shape = input_shape
        self.attention.build(query_shape, context_shape, context_shape)
        self.attention_norm.build(query_shape)
        self.ffn.build(query_shape)
        self.ffn_norm.build(query_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        query, context = inputs
        attended = self.attention(query=query, key=context, value=context,
                                  training=training)
        hidden = self.attention_norm(
            query + self.attention_dropout(attended, training=training))
        return self.ffn_norm(hidden + self.ffn(hidden, training=training))

    def get_config(self):
        return dict(super().get_config(), embedding_dim=self.embedding_dim,
                    attention_heads=self.attention_heads,
                    ffn_hidden_dim=self.ffn_hidden_dim, dropout=self.dropout_rate)
