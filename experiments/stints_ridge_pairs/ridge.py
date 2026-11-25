"""Duration-aware ridge for stint margins and game-held-out training offsets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
BATCH_ROWS = 4096


@dataclass(frozen=True)
class RidgeRateModel:
    coef: np.ndarray
    intercept: float
    penalty: float

    def predict_rate(self, design: np.ndarray) -> np.ndarray:
        """Predict home-minus-away points per minute, before applying duration."""
        rates = np.empty(len(design), dtype=np.float64)
        for start in range(0, len(design), BATCH_ROWS):
            batch = slice(start, start + BATCH_ROWS)
            rates[batch] = design[batch] @ self.coef + self.intercept
        return rates


def mean_feature_difference(home: np.ndarray, away: np.ndarray) -> np.ndarray:
    """Subtract the five-player away feature mean from the home feature mean."""
    if home.ndim != 3 or home.shape[1] != 5 or home.shape != away.shape:
        raise ValueError("Expected matching [stints, 5, features] tensors")
    result = np.empty((len(home), home.shape[2]), dtype=np.float32)
    for start in range(0, len(home), BATCH_ROWS):
        batch = slice(start, start + BATCH_ROWS)
        result[batch] = (
            home[batch].mean(axis=1, dtype=np.float32) - away[batch].mean(axis=1, dtype=np.float32)
        )
    return result


def _validate(design, margin, minutes):
    if design.ndim != 2 or not all(design.shape):
        raise ValueError("Expected a nonempty [stints, features] ridge design")
    margin = np.asarray(margin, dtype=np.float64).reshape(-1)
    minutes = np.asarray(minutes, dtype=np.float64).reshape(-1)
    if margin.shape != (len(design),) or minutes.shape != margin.shape:
        raise ValueError("Margins and durations must align with the ridge design")
    if not np.isfinite(margin).all() or not np.isfinite(minutes).all() or np.any(minutes <= 0):
        raise ValueError("Require finite margins and positive finite durations")
    return margin, minutes


def _validate_settings(penalties, delta):
    penalties = tuple(map(float, penalties))
    if not penalties or not np.isfinite(penalties).all() or min(penalties) < 0:
        raise ValueError("Require finite nonnegative ridge penalties")
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Huber delta must be finite and positive")
    return penalties


def _gram(design, margin, minutes, rows):
    """Accumulate sufficient statistics of the duration-scaled regression."""
    width = design.shape[1]
    gram = np.zeros((width + 2, width + 2))
    for start in range(0, len(rows), BATCH_ROWS):
        batch = rows[start:start + BATCH_ROWS]
        normalizer = np.sqrt(np.maximum(minutes[batch], 1.0))
        exposure = minutes[batch] / normalizer
        transformed = np.empty((len(batch), width + 2))
        transformed[:, :width] = exposure[:, None] * design[batch]
        transformed[:, width] = exposure
        transformed[:, width + 1] = margin[batch] / normalizer
        gram += transformed.T @ transformed
    return gram


def _fit_candidates(gram, count, penalties):
    """Fit mean squared duration-scaled error plus an L2 slope penalty."""
    width = len(gram) - 2
    intercept_weight = gram[width, width]
    feature_mean = gram[:width, width] / intercept_weight
    rate_mean = gram[width, width + 1] / intercept_weight
    covariance = (gram[:width, :width] - np.outer(gram[:width, width], feature_mean)) / count
    cross_covariance = (gram[:width, width + 1] - gram[:width, width] * rate_mean) / count
    eigenvalues, rotation = np.linalg.eigh(covariance)
    eigenvalues = eigenvalues.clip(min=0.0)
    rotated_target = rotation.T @ cross_covariance
    models = []
    for penalty in penalties:
        denominator = eigenvalues + penalty
        minimum = 0.0 if penalty else eigenvalues[-1] * 1e-10
        weights = np.divide(rotated_target, denominator, out=np.zeros(width), where=denominator > minimum)
        coef = rotation @ weights
        models.append(RidgeRateModel(coef, float(rate_mean - feature_mean @ coef), penalty))
    return models


def _losses(models, design, margin, minutes, rows, delta):
    """Measure candidate predictions under the neural model's validation loss."""
    coefs = np.column_stack([model.coef for model in models])
    intercepts = np.array([model.intercept for model in models])
    totals = np.zeros(len(models))
    for start in range(0, len(rows), BATCH_ROWS):
        batch = rows[start:start + BATCH_ROWS]
        time = minutes[batch, None]
        predicted = time * (design[batch] @ coefs + intercepts)
        errors = np.abs(margin[batch, None] - predicted) / np.sqrt(np.maximum(time, 1.0))
        quadratic = np.minimum(errors, delta)
        totals += (0.5 * quadratic**2 + delta * (errors - quadratic)).sum(axis=0)
    return totals / len(rows)


def select_ridge(
    train_design, train_margin, train_minutes, dev_design, dev_margin, dev_minutes,
    penalties=DEFAULT_PENALTIES, *, delta=1.5,
):
    """Choose the penalty on chronological dev data and freeze the train fit."""
    penalties = _validate_settings(penalties, delta)
    train_margin, train_minutes = _validate(train_design, train_margin, train_minutes)
    dev_margin, dev_minutes = _validate(dev_design, dev_margin, dev_minutes)
    if train_design.shape[1] != dev_design.shape[1]:
        raise ValueError("Train and dev ridge designs must have the same feature width")
    gram = _gram(train_design, train_margin, train_minutes, np.arange(len(train_design)))
    models = _fit_candidates(gram, len(train_design), penalties)
    losses = _losses(models, dev_design, dev_margin, dev_minutes, np.arange(len(dev_design)), delta)
    return models[int(np.argmin(losses))], dict(zip(penalties, losses.tolist()))


def crossfit_ridge(
    design, margin, minutes, game_ids, *, seed=42, folds=5, penalties=DEFAULT_PENALTIES, delta=1.5,
):
    """Produce each training rate without using its game's stint labels.

    For each held-out fold, the next fold serves as the inner dev partition.
    Select the penalty there, then fit it on all folds except the held-out one.
    """
    penalties = _validate_settings(penalties, delta)
    margin, minutes = _validate(design, margin, minutes)
    game_ids = np.asarray(game_ids)
    if game_ids.shape != (len(design),):
        raise ValueError("Supply one game ID per stint")
    games, game_index = np.unique(game_ids, return_inverse=True)
    if not isinstance(folds, int) or not 3 <= folds <= len(games):
        raise ValueError("Nested cross-fitting requires at least three folds with games in every fold")
    assignment = np.empty(len(games), dtype=np.int64)
    assignment[np.random.default_rng(seed).permutation(len(games))] = np.arange(len(games)) % folds
    fold_index = assignment[game_index]
    fold_rows = [np.flatnonzero(fold_index == fold) for fold in range(folds)]
    grams = [_gram(design, margin, minutes, rows) for rows in fold_rows]
    rates = np.empty(len(design), dtype=np.float32)
    fold_penalties = []
    for fold, held_out in enumerate(fold_rows):
        inner_fold = (fold + 1) % folds
        inner_dev = fold_rows[inner_fold]
        inner_gram = np.sum([gram for i, gram in enumerate(grams) if i not in (fold, inner_fold)], axis=0)
        outer_gram = inner_gram + grams[inner_fold]
        outer_count = len(design) - len(held_out)
        models = _fit_candidates(inner_gram, outer_count - len(inner_dev), penalties)
        losses = _losses(models, design, margin, minutes, inner_dev, delta)
        penalty = penalties[int(np.argmin(losses))]
        model, = _fit_candidates(outer_gram, outer_count, (penalty,))
        rates[held_out] = model.predict_rate(design[held_out])
        fold_penalties.append(penalty)
    return rates, fold_index, fold_penalties
