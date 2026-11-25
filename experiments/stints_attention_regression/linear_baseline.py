"""Train ridge regression on lineup feature differences, with optional context.

Statistics are accumulated in small batches. Only train/dev partitions are
opened, and validation MSE chooses regularization independently for each model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .audit_tensor_features import _array_header


def _read(path):
    return json.loads(Path(path).read_text())


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_batches(directory, split, batch_rows=2048):
    """Yield mean(home) - mean(away), score/clock terms, and signed margins."""
    directory = Path(directory)
    if isinstance(batch_rows, bool) or not isinstance(batch_rows, int) or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")
    names = _read(directory / "feature_manifest.json")["feature_names"]
    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        target, context = archive["margin"], archive["context"]
    if (target.ndim != 1 or context.shape != (len(target), 2)
            or not np.isfinite(target).all() or not np.isfinite(context).all()):
        raise ValueError(f"{split}: invalid margin or context arrays")
    audit = pd.read_parquet(directory / f"{split}_audit.parquet", columns=[
        "array_index", "home_points", "away_points", "start_home_points", "start_away_points", "start_tenths"])
    expected_context = np.column_stack(((audit.start_home_points - audit.start_away_points) / 20.,
                                        audit.start_tenths / 600. / 48.)).astype(np.float32)
    if (len(audit) != len(target) or not np.array_equal(audit.array_index, np.arange(len(target)))
            or not np.array_equal(target, audit.home_points.to_numpy() - audit.away_points.to_numpy())
            or not np.allclose(context, expected_context, rtol=1e-6, atol=1e-6)):
        raise ValueError(f"{split}: labels or context disagree with starting-state audit")
    with zipfile.ZipFile(directory / f"{split}.npz") as archive:
        with archive.open("home.npy") as home_stream, archive.open("away.npy") as away_stream:
            home_shape, dtype = _array_header(home_stream)
            away_shape, away_dtype = _array_header(away_stream)
            if home_shape != away_shape or home_shape != (len(target), 5, len(names)) or dtype != away_dtype:
                raise ValueError(f"{split}: invalid player tensor shapes")
            for start in range(0, len(target), batch_rows):
                count = min(batch_rows, len(target) - start)
                size = count * 5 * len(names) * dtype.itemsize
                home_bytes, away_bytes = home_stream.read(size), away_stream.read(size)
                if len(home_bytes) != size or len(away_bytes) != size:
                    raise ValueError(f"{split}: truncated player tensor")
                home = np.frombuffer(home_bytes, dtype).reshape(count, 5, len(names))
                away = np.frombuffer(away_bytes, dtype).reshape(count, 5, len(names))
                difference = home.mean(axis=1, dtype=np.float64) - away.mean(axis=1, dtype=np.float64)
                margin, elapsed = context[start:start + count].astype(np.float64).T
                features = np.column_stack((difference, margin, margin * elapsed))
                if not np.isfinite(features).all():
                    raise ValueError(f"{split}: nonfinite regression inputs")
                yield features, target[start:start + count].astype(np.float64)


def fit_ridge(covariance, cross_covariance, feature_mean, target_mean, penalty):
    """Minimize mean squared error + penalty * sum(coefficients squared)."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Ridge penalty must be finite and nonnegative")
    matrix = covariance + penalty * np.eye(len(cross_covariance))
    coefficients = np.linalg.lstsq(matrix, cross_covariance, rcond=1e-10)[0]
    intercept = float(target_mean - feature_mean @ coefficients)
    return coefficients, intercept


def run(directory, output_dir, penalties=(0., .0001, .001, .01, .1, 1.), batch_rows=2048):
    directory, output = Path(directory).resolve(), Path(output_dir).resolve()
    if (output == directory or output.is_relative_to(directory) or directory.is_relative_to(output)
            or (output.exists() and any(output.iterdir()))):
        raise ValueError("Choose fresh output separate from the prepared data")
    if not penalties or any(not math.isfinite(p) or p < 0 for p in penalties):
        raise ValueError("Provide nonnegative finite penalties")
    summary = _read(directory / "summary.json")
    if summary.get("stint_policy") != "all" or summary.get("excluded_stints") != 0:
        raise ValueError("Require all source stints")
    seen, last = set(), None
    for split in ("train", "dev"):
        audit = pd.read_parquet(directory / f"{split}_audit.parquet", columns=["game_id", "game_date"])
        dates, games = pd.to_datetime(audit.game_date), set(audit.game_id.astype(str))
        if (not games or dates.isna().any() or seen & games
                or (last is not None and dates.min() <= last)):
            raise ValueError("Require strictly chronological, disjoint training/dev games")
        seen |= games
        last = dates.max()
    names = _read(directory / "feature_manifest.json")["feature_names"]
    width = len(names) + 2
    count, target_sum = 0, 0.
    feature_sum = np.zeros(width)
    square_sum, cross_sum = np.zeros((width, width)), np.zeros(width)
    for features, target in feature_batches(directory, "train", batch_rows):
        count += len(target)
        feature_sum += features.sum(axis=0)
        target_sum += target.sum()
        square_sum += features.T @ features
        cross_sum += features.T @ target
    mean, target_mean = feature_sum / count, target_sum / count
    covariance = square_sum / count - np.outer(mean, mean)
    cross_covariance = cross_sum / count - mean * target_mean
    models = []
    for context in (False, True):
        columns = width if context else len(names)
        for penalty in penalties:
            coefficient, intercept = fit_ridge(covariance[:columns, :columns], cross_covariance[:columns],
                                               mean[:columns], target_mean, penalty)
            padded = np.pad(coefficient, (0, width - columns))
            models.append(dict(use_context=context, penalty=penalty, coefficients=padded, intercept=intercept))
    matrix = np.column_stack([model["coefficients"] for model in models])
    intercepts = np.array([model["intercept"] for model in models])
    for split in ("train", "dev"):
        samples, squared, absolute, constant_squared = 0, np.zeros(len(models)), np.zeros(len(models)), 0.
        for features, target in feature_batches(directory, split, batch_rows):
            errors = features @ matrix + intercepts - target[:, None]
            squared += np.square(errors).sum(axis=0)
            absolute += np.abs(errors).sum(axis=0)
            constant_squared += float(np.square(target - target_mean).sum())
            samples += len(target)
        if samples != summary["counts"][split]["examples"]:
            raise ValueError(f"{split}: example count changed")
        for index, model in enumerate(models):
            mse = float(squared[index] / samples)
            model[split] = dict(examples=samples, mse=mse, rmse=math.sqrt(mse),
                                mae=float(absolute[index] / samples), constant_mse=constant_squared / samples)
    output.mkdir(parents=True, exist_ok=True)
    selected = {}
    for context in (False, True):
        label = "with_context" if context else "players_only"
        best = min((m for m in models if m["use_context"] == context), key=lambda m: m["dev"]["mse"])
        np.savez_compressed(output / f"{label}.npz", coefficients=best["coefficients"],
                            intercept=np.array(best["intercept"]),
                            feature_names=np.asarray([*names, "starting_margin_div_20", "margin_times_elapsed"]))
        selected[label] = {key: value for key, value in best.items() if key != "coefficients"}
    result = dict(objective="point_difference", selection_metric="unweighted dev MSE", test_evaluated=False,
                  data_dir=str(directory), train_mean=target_mean, selected=selected,
                  feature_definition="mean(home) - mean(away), optionally starting margin/20 and margin/20 * elapsed/48",
                  input_sha256={name: _hash(directory / name) for name in (
                      "train.npz", "dev.npz", "train_audit.parquet", "dev_audit.parquet",
                      "feature_manifest.json", "preprocessing.json", "summary.json")})
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    rows = [dict(use_context=m["use_context"], penalty=m["penalty"], intercept=m["intercept"],
                 train_mse=m["train"]["mse"], dev_mse=m["dev"]["mse"],
                 dev_rmse=m["dev"]["rmse"], dev_mae=m["dev"]["mae"]) for m in models]
    with (output / "ridge_search.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--penalties", type=float, nargs="+", default=[0., .0001, .001, .01, .1, 1.])
    parser.add_argument("--batch-rows", type=int, default=2048)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.penalties, args.batch_rows)


if __name__ == "__main__":
    main()
