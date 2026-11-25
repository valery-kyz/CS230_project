"""The same small feature encoder is applied to every player."""
import keras


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class PlayerEncoder(keras.layers.Layer):
    def __init__(self, hidden_dim=64, embedding_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.network = keras.Sequential([
            keras.layers.Dense(hidden_dim, activation="relu", name="hidden"),
            keras.layers.Dense(embedding_dim, activation="relu", name="embedding"),
        ], name="player_features")

    def build(self, input_shape):
        self.network.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        return self.network(inputs)

    def get_config(self):
        return dict(super().get_config(), hidden_dim=self.hidden_dim,
                    embedding_dim=self.embedding_dim)
