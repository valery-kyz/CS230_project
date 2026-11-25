"""Small signed score/clock correction without a separate prediction MLP."""
import keras


@keras.saving.register_keras_serializable(package="StintsAttentionRegression")
class StartingContext(keras.layers.Layer):
    """Condition the lineup difference on starting margin and elapsed time.

    Context is [starting home margin / 20, elapsed game minutes / 48].
    All three terms reverse sign when teams and starting margin are swapped;
    the separately learned home advantage stays fixed.
    """

    def build(self, input_shape):
        self.coefficients = self.add_weight(name="coefficients", shape=(3,),
                                            initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        lineup_difference, context = inputs
        margin, elapsed = context[:, :1], context[:, 1:2]
        score, score_clock, lineup_clock = self.coefficients[0], self.coefficients[1], self.coefficients[2]
        return (lineup_difference + score * margin + score_clock * margin * elapsed
                + lineup_clock * lineup_difference * elapsed)
