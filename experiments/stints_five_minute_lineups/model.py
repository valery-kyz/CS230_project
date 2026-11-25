"""Apply one shared matchup model to every actual lineup inside a window.

The inner network returns a five-minute-equivalent point margin for a fixed
5-vs-5 matchup. Weighting each prediction by its observed fraction of the
window integrates those rates over the full five minutes. Actual opponents
remain paired within each source stint, including intervals shorter than a
second. This is conditional modeling given the supplied rotation sequence.
"""
from __future__ import annotations

import keras
from keras import ops

from experiments.stints_five_minute_windows.model import (
    DESCRIPTIONS, VARIANTS, build_model as build_matchup_model,
)


@keras.saving.register_keras_serializable(package="StintsFiveMinuteLineups")
class DurationWeightedLineups(keras.layers.Layer):
    """Integrate a shared fixed-lineup model over observed window fractions.

    ``duration_weights`` has shape (batch, segments), contains nonnegative
    fractions, and must sum to one for every window. Prepared-data validation
    enforces that contract. Only positive-weight segments enter the inner
    model. Padding therefore adds no attention work and cannot affect a
    prediction even if its dummy features contain NaN or infinity.

    Only the WINDOW-START score and clock are repeated across sub-stints;
    intermediate or ending scores never enter the model.
    """

    def __init__(self, segment_model, feature_count, **kwargs):
        super().__init__(**kwargs)
        self.segment_model = segment_model
        self.feature_count = int(feature_count)
        self.use_context = any(tensor.name.split(":")[0] == "context"
                               for tensor in segment_model.inputs)

    def build(self, input_shape):
        home, away = input_shape["home"], input_shape["away"]
        weights = input_shape["duration_weights"]
        if (len(home) != 4 or len(away) != 4 or tuple(home[2:]) != (5, self.feature_count)
                or tuple(away[2:]) != (5, self.feature_count) or len(weights) != 2):
            raise ValueError("Require home/away (B,S,5,F) and duration_weights (B,S)")
        if self.use_context and (len(input_shape["context"]) != 2 or input_shape["context"][-1] != 2):
            raise ValueError("Require window-start context (B,2)")
        super().build(input_shape)

    def call(self, inputs, training=None):
        home, away, weights = inputs["home"], inputs["away"], inputs["duration_weights"]
        batch, segments = ops.shape(home)[0], ops.shape(home)[1]
        active = ops.nonzero(ops.reshape(weights > 0, (-1,)))[0]
        windows = ops.floor_divide(active, segments)
        features = dict(home=ops.take(ops.reshape(home, (-1, 5, self.feature_count)), active, axis=0),
                        away=ops.take(ops.reshape(away, (-1, 5, self.feature_count)), active, axis=0))
        if self.use_context:
            features["context"] = ops.take(inputs["context"], windows, axis=0)
        prediction = self.segment_model(features, training=training)
        fractions = ops.take(ops.reshape(weights, (-1,)), active, axis=0)
        return ops.segment_sum(prediction * fractions[:, None], windows,
                               num_segments=batch, sorted=False)

    def compute_output_shape(self, input_shape):
        return (input_shape["home"][0], 1)

    def get_config(self):
        return dict(super().get_config(), feature_count=self.feature_count,
                    segment_model=keras.saving.serialize_keras_object(self.segment_model))

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        segment_model = keras.saving.deserialize_keras_object(config.pop("segment_model"))
        return cls(segment_model=segment_model, **config)


def build_model(variant="attention", feature_count=452, encoder_hidden_dim=64,
                embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                dropout=0.1, home_advantage_init=0.0, use_context=True):
    """Build a five-minute margin model using all actual fixed-lineup segments.

    Home/away: (batch, segments, 5, feature_count).
    Duration weights: (batch, segments), observed seconds divided by 300.
    Optional context: (batch, 2), initial margin /20 and initial minutes /48.

    No player vectors from different stints are averaged before modeling.
    Self/cross attention runs within each exact 5-vs-5 matchup. The four arms
    retain the previous experiment's architecture and parameter counts.
    """
    segment_model = build_matchup_model(variant, feature_count=feature_count,
        encoder_hidden_dim=encoder_hidden_dim, embedding_dim=embedding_dim,
        attention_heads=attention_heads, ffn_hidden_dim=ffn_hidden_dim,
        dropout=dropout, home_advantage_init=home_advantage_init,
        use_context=use_context)
    home = keras.Input((None, 5, int(feature_count)), name="home", dtype="float32")
    away = keras.Input((None, 5, int(feature_count)), name="away", dtype="float32")
    weights = keras.Input((None,), name="duration_weights", dtype="float32")
    inputs = dict(home=home, away=away, duration_weights=weights)
    if use_context:
        inputs["context"] = keras.Input((2,), name="context", dtype="float32")
    prediction = DurationWeightedLineups(segment_model, int(feature_count),
                                         name="window_aggregation")(inputs)
    return keras.Model(inputs=inputs, outputs=prediction,
                       name=f"observed_five_minute_{variant}")


def load_model(path):
    """Register the inner model's layers and restore a saved window model."""
    return keras.models.load_model(path, compile=False)
