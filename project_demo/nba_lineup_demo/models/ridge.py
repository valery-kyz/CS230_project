"""Float64 ridge fitting and its fixed Keras scoring layer."""

import keras
import numpy as np
from keras import ops


FEATURE_COUNT = 507
CORE_INPUTS = ("home", "away", "home_weights", "away_weights")
RIDGE_PENALTY = 0.1
FOLDS = 5


def roster_difference(inputs):
    """Return minute-weighted home profiles minus away profiles."""
    home = np.einsum("bp,bpf->bf", inputs["home_weights"], inputs["home"], dtype=np.float64)
    away = np.einsum("bp,bpf->bf", inputs["away_weights"], inputs["away"], dtype=np.float64)
    return home - away


def fit_ridge(design, margins, penalty=RIDGE_PENALTY):
    """Minimize mean squared margin error plus the squared-coefficient penalty."""
    design = np.asarray(design, dtype=np.float64)
    margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    mean_design = design.mean(axis=0)
    mean_margin = margins.mean()
    centered = design - mean_design
    gram = centered.T @ centered / len(margins)
    right = centered.T @ (margins - mean_margin) / len(margins)
    coefficients = np.linalg.solve(gram + penalty * np.eye(design.shape[1]), right)
    return coefficients, float(mean_margin - mean_design @ coefficients)


def crossfit_ridge(design, margins, seed=42):
    """Score each training game with a ridge fit from the other four folds."""
    margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    if len(margins) < FOLDS:
        raise ValueError("Ridge calibration requires at least five training games")

    order = np.random.default_rng(seed).permutation(len(margins))
    scores = np.empty(len(margins), dtype=np.float64)
    fold_ids = np.empty(len(margins), dtype=np.int64)
    for fold, held_out in enumerate(np.array_split(order, FOLDS)):
        train = np.setdiff1d(order, held_out)
        coefficients, intercept = fit_ridge(design[train], margins[train])
        scores[held_out] = design[held_out] @ coefficients + intercept
        fold_ids[held_out] = fold
    return scores, fold_ids


def fit_probability_scale(margins, winners):
    """Find the positive slope minimizing win log loss with zero intercept."""
    margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    winners = np.asarray(winners, dtype=np.float64).reshape(-1)

    def derivative(scale):
        probability = np.exp(-np.logaddexp(0, -scale * margins))
        return np.mean(margins * (probability - winners))

    spread = margins.std()
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError("Ridge calibration requires varying finite out-of-fold margins")
    low, high = 0.0, 100.0 / spread
    if not (derivative(low) < 0 < derivative(high)):
        raise ValueError("Training data has no finite positive ridge probability scale")
    for _ in range(60):
        midpoint = (low + high) / 2
        if derivative(midpoint) > 0:
            high = midpoint
        else:
            low = midpoint
    return (low + high) / 2


@keras.saving.register_keras_serializable(package="nba_lineup_demo")
class FrozenRidge(keras.layers.Layer):
    """Score the fitted margin and its scaled home-win logit."""

    def __init__(self, **kwargs):
        kwargs.setdefault("dtype", "float64")
        kwargs["trainable"] = False
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.coefficients = self.add_weight(
            name="coefficients", shape=(FEATURE_COUNT, 1), initializer="zeros", trainable=False
        )
        self.intercept = self.add_weight(name="intercept", shape=(), initializer="zeros", trainable=False)
        self.scale = self.add_weight(name="scale", shape=(), initializer="ones", trainable=False)
        super().build(input_shape)

    def call(self, inputs):
        home = ops.einsum("bp,bpf->bf", inputs["home_weights"], inputs["home"])
        away = ops.einsum("bp,bpf->bf", inputs["away_weights"], inputs["away"])
        margin = ops.matmul(home - away, self.coefficients) + self.intercept
        return margin, self.scale * margin


def roster_inputs(roster_width):
    """Create the four shared model inputs for one prepared roster width."""
    return {
        "home": keras.Input((roster_width, FEATURE_COUNT), name="home"),
        "away": keras.Input((roster_width, FEATURE_COUNT), name="away"),
        "home_weights": keras.Input((roster_width,), name="home_weights"),
        "away_weights": keras.Input((roster_width,), name="away_weights"),
    }


def build_ridge(roster_width, coefficients, intercept, scale):
    """Build the standalone ridge model using the fitted training values."""
    inputs = roster_inputs(roster_width)
    layer = FrozenRidge(name="frozen_ridge")
    margin, logit = layer(inputs)
    layer.set_weights([
        np.asarray(coefficients, dtype=np.float64).reshape(FEATURE_COUNT, 1),
        np.asarray(intercept, dtype=np.float64),
        np.asarray(scale, dtype=np.float64),
    ])
    return keras.Model(inputs, {"margin": margin, "logit": logit}, name="ridge")
