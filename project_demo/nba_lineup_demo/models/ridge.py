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
    home_team_profile = np.einsum("bp,bpf->bf", inputs["home_weights"], inputs["home"], dtype=np.float64)
    away_team_profile = np.einsum("bp,bpf->bf", inputs["away_weights"], inputs["away"], dtype=np.float64)
    return home_team_profile - away_team_profile


def fit_ridge(design, margins, penalty=RIDGE_PENALTY):
    """Minimize mean squared margin error plus the squared-coefficient penalty."""
    roster_differences = np.asarray(design, dtype=np.float64)
    game_margins = np.asarray(margins, dtype=np.float64).reshape(-1)

    # Center the training data so the intercept remains unpenalized.
    mean_roster_difference = roster_differences.mean(axis=0)
    mean_game_margin = game_margins.mean()
    centered_features = roster_differences - mean_roster_difference

    # Solve the regularized normal equations.
    feature_gram = centered_features.T @ centered_features / len(game_margins)
    feature_margin_covariance = centered_features.T @ (game_margins - mean_game_margin) / len(game_margins)
    coefficients = np.linalg.solve(
        feature_gram + penalty * np.eye(roster_differences.shape[1]), feature_margin_covariance
    )

    return coefficients, float(mean_game_margin - mean_roster_difference @ coefficients)


def crossfit_ridge(design, margins, seed=42):
    """Score each training game with a ridge fit from the other four folds."""
    game_margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    if len(game_margins) < FOLDS:
        raise ValueError("Ridge calibration requires at least five training games")

    # Build seeded folds for out-of-fold margin predictions.
    shuffled_game_indices = np.random.default_rng(seed).permutation(len(game_margins))
    out_of_fold_margins = np.empty(len(game_margins), dtype=np.float64)
    fold_ids = np.empty(len(game_margins), dtype=np.int64)

    for fold, held_out_games in enumerate(np.array_split(shuffled_game_indices, FOLDS)):
        fit_games = np.setdiff1d(shuffled_game_indices, held_out_games)
        coefficients, intercept = fit_ridge(design[fit_games], game_margins[fit_games])
        out_of_fold_margins[held_out_games] = design[held_out_games] @ coefficients + intercept
        fold_ids[held_out_games] = fold

    return out_of_fold_margins, fold_ids


def fit_probability_scale(margins, winners):
    """Find the positive slope minimizing win log loss with zero intercept."""
    predicted_margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    home_wins = np.asarray(winners, dtype=np.float64).reshape(-1)

    def log_loss_derivative(scale):
        home_win_probability = np.exp(-np.logaddexp(0, -scale * predicted_margins))
        return np.mean(predicted_margins * (home_win_probability - home_wins))

    # Find a finite interval containing the positive calibration slope.
    margin_std = predicted_margins.std()
    if not np.isfinite(margin_std) or margin_std <= 0:
        raise ValueError("Ridge calibration requires varying finite out-of-fold margins")
    low, high = 0.0, 100.0 / margin_std
    if not (log_loss_derivative(low) < 0 < log_loss_derivative(high)):
        raise ValueError("Training data has no finite positive ridge probability scale")

    # Use bisection to find the zero of the log-loss derivative.
    for _ in range(60):
        midpoint = (low + high) / 2
        if log_loss_derivative(midpoint) > 0:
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
        # Pool player profiles by minute shares.
        home_team_profile = ops.einsum("bp,bpf->bf", inputs["home_weights"], inputs["home"])
        away_team_profile = ops.einsum("bp,bpf->bf", inputs["away_weights"], inputs["away"])

        # Predict the margin and convert it to a home-win logit.
        predicted_margin = ops.matmul(home_team_profile - away_team_profile, self.coefficients) + self.intercept
        return predicted_margin, self.scale * predicted_margin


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
    ridge_scorer = FrozenRidge(name="frozen_ridge")
    predicted_margin, home_win_logit = ridge_scorer(inputs)

    # Load the fitted Ridge parameters into the frozen layer.
    ridge_scorer.set_weights([
        np.asarray(coefficients, dtype=np.float64).reshape(FEATURE_COUNT, 1),
        np.asarray(intercept, dtype=np.float64),
        np.asarray(scale, dtype=np.float64),
    ])

    return keras.Model(inputs, {"margin": predicted_margin, "logit": home_win_logit}, name="ridge")
