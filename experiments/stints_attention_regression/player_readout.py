"""One shared linear score per player, summed with opposing team signs."""
import keras
from keras import ops


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class PlayerReadout(keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.player_score = keras.layers.Dense(1, use_bias=False, name="player_score")

    def build(self, input_shape):
        self.player_score.build(input_shape[0])
        super().build(input_shape)

    def call(self, inputs):
        home, away = inputs
        return (ops.sum(self.player_score(home), axis=1)
                - ops.sum(self.player_score(away), axis=1))
