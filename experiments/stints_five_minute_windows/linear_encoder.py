"""A shared feature projection for the encoder ablation."""
import keras


@keras.saving.register_keras_serializable(package="StintsFiveMinuteWindows")
class LinearEncoder(keras.layers.Layer):
    """Project each player's features without hidden layers or activation."""

    def __init__(self, embedding_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = int(embedding_dim)
        self.projection = keras.layers.Dense(self.embedding_dim, name="projection")

    def build(self, input_shape):
        self.projection.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        return self.projection(inputs)

    def get_config(self):
        return dict(super().get_config(), embedding_dim=self.embedding_dim)
