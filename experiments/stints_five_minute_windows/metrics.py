"""Regression summaries for fixed five-minute windows, clustered by game."""
from __future__ import annotations

import math

import numpy as np


WINDOW_MINUTES = 5.0


def _aligned(predictions, targets, game_ids=None):
    prediction = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target = np.asarray(targets, dtype=np.float64).reshape(-1)
    if (not len(target) or prediction.shape != target.shape
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("Require nonempty, finite, aligned predictions and targets")
    games = None
    if game_ids is not None:
        games = np.asarray(game_ids).reshape(-1).astype(str)
        if games.shape != target.shape or any(not game.strip() for game in games):
            raise ValueError("Require one nonempty game ID per window")
    return prediction, target, games


def _constant(value):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value):
        raise ValueError("The constant prediction must be a finite scalar")
    return float(value)


def _scores(prediction, target, games, reference):
    squared = np.square(prediction - target)
    mse = float(squared.mean())
    reference_mse = float(np.square(target - reference).mean())
    centered_prediction = prediction - prediction.mean()
    centered_target = target - target.mean()
    denominator = float(np.sqrt(np.square(centered_prediction).sum()
                                * np.square(centered_target).sum()))
    correlation = (float(np.clip(np.dot(centered_prediction, centered_target) / denominator, -1., 1.))
                   if denominator > 0 else None)
    unique, inverse = np.unique(games, return_inverse=True)
    group_mse = np.bincount(inverse, weights=squared) / np.bincount(inverse)
    mae = float(np.abs(prediction - target).mean())
    return dict(examples=len(target), games=len(unique), mse=mse, rmse=math.sqrt(mse), mae=mae,
                pearson_r=correlation, r2=1. - mse / reference_mse if reference_mse > 0 else None,
                rate_mse=mse / WINDOW_MINUTES ** 2, rate_rmse=math.sqrt(mse) / WINDOW_MINUTES,
                rate_mae=mae / WINDOW_MINUTES, mean_game_mse=float(group_mse.mean()))


def regression_metrics(predictions, targets, game_ids, constant=None):
    """Score five-minute margins; rate metrics use the same targets divided by five.

    With ``constant``, R² measures improvement over the training-mean predictor
    supplied by the caller. Otherwise its reference is the evaluation mean.
    The equal-game metric gives every game the same weight even if coverage
    differs. No window-level standard error is reported for overlapping rows.
    """
    prediction, target, games = _aligned(predictions, targets, game_ids)
    reference = float(target.mean()) if constant is None else _constant(constant)
    result = _scores(prediction, target, games, reference)
    result["r2_reference"] = "evaluation_mean" if constant is None else "training_mean"
    if constant is not None:
        result["constant_baseline"] = _scores(np.full_like(target, reference), target, games, reference)
        result["constant_baseline"]["prediction"] = reference
    return result


def calibration_bins(predictions, targets, bins=10):
    """Summarize actual versus predicted margins in prediction-quantile groups.

    Tied predictions stay together, so constant predictors produce one group.
    The row counts describe coverage, not independent sample sizes.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    prediction, target, _ = _aligned(predictions, targets)
    edges = np.unique(np.quantile(prediction, np.linspace(0., 1., bins + 1)))
    assignments = (np.zeros(len(target), dtype=int) if len(edges) == 1
                   else np.searchsorted(edges[1:-1], prediction, side="right"))
    result = []
    for group in np.unique(assignments):
        selected = assignments == group
        result.append(dict(bin=int(group), count=int(selected.sum()),
                           lower=float(prediction[selected].min()), upper=float(prediction[selected].max()),
                           predicted_mean=float(prediction[selected].mean()),
                           observed_mean=float(target[selected].mean())))
    return result


def game_bootstrap_improvement(predictions, targets, game_ids, constant, *, replicates=1000, seed=42):
    """Paired MSE-improvement intervals, resampling entire games with replacement.

    Positive improvement means lower MSE than the fixed training-mean baseline.
    Predictions and the baseline are never refitted during bootstrap sampling.
    """
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    prediction, target, games = _aligned(predictions, targets, game_ids)
    baseline = _constant(constant)
    unique, inverse = np.unique(games, return_inverse=True)
    count = np.bincount(inverse)
    model_sum = np.bincount(inverse, weights=np.square(prediction - target))
    baseline_sum = np.bincount(inverse, weights=np.square(baseline - target))
    random = np.random.default_rng(seed)
    improvements, percentages = [], []
    for start in range(0, replicates, 100):
        draw = random.integers(0, len(unique), size=(min(100, replicates-start), len(unique)))
        totals = count[draw].sum(axis=1)
        model = model_sum[draw].sum(axis=1) / totals
        null = baseline_sum[draw].sum(axis=1) / totals
        improvements.extend((null - model).tolist())
        valid = null > 0
        percentages.extend((100. * (null[valid] - model[valid]) / null[valid]).tolist())
    model_mse, baseline_mse = float(model_sum.sum()/len(target)), float(baseline_sum.sum()/len(target))
    return dict(unit="game", games=len(unique), windows=len(target), replicates=replicates, seed=int(seed),
                model_mse=model_mse, baseline_mse=baseline_mse,
                mse_improvement=baseline_mse-model_mse,
                mse_improvement_ci95=np.quantile(improvements, [.025, .975]).tolist(),
                improvement_percent=(100. * (baseline_mse-model_mse)/baseline_mse if baseline_mse > 0 else None),
                improvement_percent_ci95=(np.quantile(percentages, [.025, .975]).tolist() if percentages else None))
