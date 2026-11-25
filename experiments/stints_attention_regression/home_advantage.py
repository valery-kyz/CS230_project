"""A trainable venue offset in points per stint."""
import keras


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class HomeAdvantage(keras.layers.Layer):
    def __init__(self, initial_value=0.0, **kwargs):
        super().__init__(**kwargs)
        self.initial_value = float(initial_value)

    def build(self, input_shape):
        self.advantage = self.add_weight(
            name="advantage", shape=(),
            initializer=keras.initializers.Constant(self.initial_value),
            trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.advantage

    def get_config(self):
        return dict(super().get_config(), initial_value=self.initial_value)
