"""Preserve a linear prediction while attention learns a correction."""
import keras


@keras.saving.register_keras_serializable(package="StintsFiveMinuteWindows")
class GatedResidual(keras.layers.Layer):
    """Return baseline + gate * correction, initially exactly the baseline.

    The scalar gate learns on the first update. Once it opens, gradients also
    reach the attention branch. Applying the gate to a signed correction
    preserves the model's team-swap property.
    """

    def __init__(self, initial_gate=0.0, **kwargs):
        super().__init__(**kwargs)
        self.initial_gate = float(initial_gate)

    def build(self, input_shape):
        self.gate = self.add_weight(
            name="gate", shape=(), trainable=True,
            initializer=keras.initializers.Constant(self.initial_gate))
        super().build(input_shape)

    def call(self, inputs):
        baseline, correction = inputs
        return baseline + self.gate * correction

    def get_config(self):
        return dict(super().get_config(), initial_gate=self.initial_gate)
