"""Attach identical exposure-aware scoring heads to the unchanged outcome model."""
import math

import keras

from experiments.stints_embedding_only.model import build_model as build_outcome_model


def build_model(num_players, **config):
    probability = build_outcome_model(num_players, use_context=True, **config)
    context = probability.get_layer("full_context").output
    inputs = {tensor.name.split(":")[0]: tensor for tensor in probability.inputs}
    means = []
    # Construct auxiliary layers after the complete probability model so its
    # initialization remains identical to the earlier BCE-only experiment.
    for side in ("home", "away"):
        rate = keras.Sequential([
            keras.Input((int(context.shape[-1]),)),
            keras.layers.Dense(config.get("scorer_hidden_dim", 32), activation="relu"),
            keras.layers.Dense(1, activation="softplus",
                bias_initializer=keras.initializers.Constant(math.log(math.expm1(2.3)))),
        ], name=f"{side}_rate_head")(context)
        means.append(keras.layers.Multiply(name=f"{side}_points")([rate, inputs["minutes"]]))
    points = keras.layers.Concatenate(name="points")(means)
    network = keras.Model(inputs=inputs, outputs={"outcome": probability.output, "points": points},
                          name="stints_point_auxiliary")
    return network, probability


def inference_model(network):
    inputs = {tensor.name.split(":")[0]: tensor for tensor in network.inputs}
    return keras.Model(inputs, network.output["outcome"], name="stints_point_auxiliary_score")
