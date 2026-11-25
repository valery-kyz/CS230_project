"""Try to memorize a small, contradiction-free subset of training stints.

This is an optimization diagnostic, not a generalization estimate. Candidate
player tensors are streamed from a bounded prefix of train.npz. Development
and test files are never read. Duplicate effective inputs, reversed matchup
pairs and identical home/away multisets are excluded from this diagnostic only.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from .audit_tensor_features import _array_header
from .data import DEFAULT_DATA_DIR, StintSplit
from .model import build_model


@dataclass(frozen=True)
class SubsetSelection:
    data: StintSplit
    indices: np.ndarray
    fingerprints: tuple[tuple[str, str], ...]
    skipped_identical_inputs: int
    skipped_repeated_or_swapped_inputs: int
    eligible_unique_pairs: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive_integer(value, name):
    _require(isinstance(value, int) and not isinstance(value, bool) and value > 0,
             f"{name} must be a positive integer")


def _team_fingerprint(players):
    # A player has no slot identity. Normalize signed zero so equivalent float
    # inputs cannot acquire different identities from their byte encodings.
    rows = np.array(players, dtype="<f4", copy=True)
    rows[rows == 0] = 0
    return hashlib.sha256(b"".join(sorted(row.tobytes() for row in rows))).hexdigest()


def select_subset(split, count=32, seed=42):
    """Choose unique effective matchups, with loss/tie/win coverage when count>=3."""
    _positive_integer(count, "count")
    _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
             "seed must be a nonnegative integer")
    _require(split.split == "train", "Memorization may use the training partition only")
    home, away = split.features["home"], split.features["away"]
    _require(home.ndim == 3 and home.shape == away.shape and home.shape[1] == 5
             and len(home) == len(split), "Require aligned five-player lineup tensors")
    _require(np.isfinite(home).all() and np.isfinite(away).all()
             and np.isfinite(split.target).all(), "Require finite effective inputs and labels")
    order = np.random.default_rng(seed).permutation(len(split))
    seen, eligible, fingerprints = set(), [], {}
    identical = repeated = 0
    for index in order:
        first = _team_fingerprint(home[index])
        second = _team_fingerprint(away[index])
        if first == second:
            identical += 1
            continue
        unordered_pair = tuple(sorted((first, second)))
        if unordered_pair in seen:
            repeated += 1
            continue
        seen.add(unordered_pair)
        eligible.append(int(index))
        fingerprints[int(index)] = (first, second)
    _require(len(eligible) >= count,
             f"Only {len(eligible)} eligible unique matchups among {len(split)} training candidates; need {count}")
    labels = split.target.reshape(-1)
    if count >= 3:
        groups = {sign: [index for index in eligible if np.sign(labels[index]) == sign]
                  for sign in (-1, 0, 1)}
        _require(all(groups.values()), "Unique candidates must include negative, zero and positive point margins")
        chosen = []
        # Round-robin preserves label variety without depending on the much more
        # common class in a particular chronological prefix.
        for rank in range(max(map(len, groups.values()))):
            for sign in (-1, 0, 1):
                if rank < len(groups[sign]) and len(chosen) < count:
                    chosen.append(groups[sign][rank])
            if len(chosen) == count:
                break
    else:
        chosen = eligible[:count]
    indices = np.asarray(chosen, dtype=np.int64)
    subset = StintSplit(
        features={key: value[indices].copy() for key, value in split.features.items()},
        target=split.target[indices].copy(),
        metadata={key: value[indices].copy() for key, value in split.metadata.items()},
        game_ids=split.game_ids[indices].copy(), dates=split.dates[indices].copy(),
        stint_ids=split.stint_ids[indices].copy(), split="train",
    )
    return SubsetSelection(subset, indices, tuple(fingerprints[int(index)] for index in indices),
                           identical, repeated, len(eligible))


def load_train_prefix(directory, candidate_rows=4096):
    """Read bounded player tensor prefixes, plus small train-only audit arrays."""
    _positive_integer(candidate_rows, "candidate_rows")
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    _require(summary.get("stint_policy") == "all" and summary.get("excluded_stints", 0) == 0,
             "Require an all-stints prepared dataset")
    manifest = json.loads((directory / "feature_manifest.json").read_text())
    state = json.loads((directory / "preprocessing.json").read_text())
    names = manifest["feature_names"]
    _require(names == state["feature_names"] and len(names) == len(set(names)),
             "Feature order must agree with the saved training preprocessing")
    audit = pd.read_parquet(directory / "train_audit.parquet")
    _require(len(audit) > 0 and np.array_equal(audit.array_index, np.arange(len(audit))),
             "Training audit array_index must align with tensor rows")
    _require(summary["counts"]["train"]["examples"] == len(audit),
             "Training summary count differs from the audit")
    _require(not audit[["game_id", "stint_id", "game_date"]].isna().any().any()
             and not audit.duplicated(["game_id", "stint_id"]).any(), "Invalid training row identifiers")
    count = min(candidate_rows, len(audit))
    features = {}
    with zipfile.ZipFile(directory / "train.npz") as archive:
        for side in ("home", "away"):
            with archive.open(f"{side}.npy") as stream:
                shape, dtype = _array_header(stream)
                _require(shape == (len(audit), 5, len(names)), "Training player tensor has an unexpected shape")
                size = count * 5 * len(names) * dtype.itemsize
                payload = stream.read(size)
                _require(len(payload) == size, "Truncated training player tensor")
                features[side] = np.frombuffer(payload, dtype=dtype).reshape(count, 5, len(names)).copy()
        small = {}
        for key in ("margin", "duration_seconds"):
            with archive.open(f"{key}.npy") as stream:
                small[key] = np.lib.format.read_array(stream, allow_pickle=False)
            _require(small[key].shape == (len(audit),) and small[key].dtype == np.float32
                     and np.isfinite(small[key]).all(), f"Invalid training {key} array")
    audit = audit.iloc[:count].copy()
    _require(all(np.isfinite(value).all() for value in features.values()), "Nonfinite training player inputs")
    points = audit[["home_points", "away_points"]].to_numpy(np.float64)
    _require(np.all(np.isfinite(points)) and np.all(points >= 0) and np.all(points == np.floor(points)),
             "Invalid stint point totals")
    margin = small["margin"][:count]
    _require(np.array_equal(margin, points[:, 0] - points[:, 1]), "Point labels disagree with the training audit")
    duration = audit.duration_seconds.to_numpy(np.float32)
    _require(np.all(duration > 0) and np.array_equal(duration, small["duration_seconds"][:count]),
             "Training durations disagree with the audit")
    metadata = {
        "duration_seconds": duration,
        "start_period": audit.start_period.to_numpy(np.float32),
        "start_seconds_remaining": audit.start_seconds_remaining.to_numpy(np.float32),
        "start_score_margin": (audit.start_home_points - audit.start_away_points).to_numpy(np.float32),
        "starters_on_court": audit.starters_on_court.to_numpy(np.float32),
    }
    _require(all(np.isfinite(value).all() for value in metadata.values()), "Nonfinite training metadata")
    dates = pd.to_datetime(audit.game_date, utc=True).dt.tz_convert(None).dt.normalize().to_numpy()
    return StintSplit(features=features, target=margin.reshape(-1, 1), metadata=metadata,
                      game_ids=audit.game_id.astype(str).to_numpy(), dates=dates,
                      stint_ids=audit.stint_id.astype(str).to_numpy(), split="train")


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir, output_dir, *, examples=32, max_steps=2000, learning_rate=0.001,
        seed=42, candidate_rows=4096, log_every=20, mse_threshold=0.01,
        max_error_threshold=0.5, threads=4, model_config=None, verbose=True):
    """Fit one fixed training subset with neutral weights and zero dropout."""
    for name, value in (("examples", examples), ("max_steps", max_steps),
                        ("candidate_rows", candidate_rows), ("log_every", log_every), ("threads", threads)):
        _positive_integer(value, name)
    for name, value in (("learning_rate", learning_rate), ("mse_threshold", mse_threshold),
                        ("max_error_threshold", max_error_threshold)):
        _require(not isinstance(value, bool) and isinstance(value, (float, int))
                 and math.isfinite(value) and value > 0, f"{name} must be finite and positive")
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    _require(output_dir != data_dir and not output_dir.is_relative_to(data_dir)
             and not data_dir.is_relative_to(output_dir), "Keep diagnostic output separate from prepared data")
    _require(not output_dir.exists() or not any(output_dir.iterdir()), "Use a fresh diagnostic output directory")
    _require(keras.backend.backend() == "tensorflow", "This diagnostic requires KERAS_BACKEND=tensorflow")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    keras.utils.set_random_seed(seed)
    candidates = load_train_prefix(data_dir, candidate_rows)
    selection = select_subset(candidates, examples, seed)
    subset = selection.data
    config = dict(feature_count=subset.features["home"].shape[-1], encoder_hidden_dim=64,
                  embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
                  dropout=0.0, home_advantage_init=0.0)
    config.update(model_config or {})
    _require(config["feature_count"] == subset.features["home"].shape[-1], "Model feature count differs from prepared data")
    config["dropout"] = 0.0
    network = build_model(**config)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    inputs = {key: tf.constant(value) for key, value in subset.features.items()}
    target = tf.constant(subset.target)

    @tf.function
    def update():
        with tf.GradientTape() as tape:
            prediction = network(inputs, training=False)
            loss = tf.reduce_mean(tf.square(prediction - target))
        gradients = tape.gradient(loss, network.trainable_variables)
        optimizer.apply_gradients(zip(gradients, network.trainable_variables))
        return loss

    def measure(step):
        prediction = np.asarray(network(inputs, training=False)).reshape(-1)
        _require(np.isfinite(prediction).all(), "Memorization produced nonfinite predictions")
        error = prediction.astype(float) - subset.target.reshape(-1)
        return dict(step=int(step), mse=float(np.mean(error ** 2)), rmse=float(np.sqrt(np.mean(error ** 2))),
                    mae=float(np.mean(np.abs(error))), max_absolute_error=float(np.abs(error).max()))

    def passed(row):
        return row["mse"] <= mse_threshold and row["max_absolute_error"] <= max_error_threshold

    history = [measure(0)]
    best = history[0]
    best_weights = network.get_weights()
    if verbose:
        print(json.dumps(best), flush=True)
    completed_steps = 0
    if not passed(best):
        for step in range(1, max_steps + 1):
            loss = update()
            _require(bool(tf.math.is_finite(loss)), "Memorization produced nonfinite MSE")
            completed_steps = step
            if step % log_every == 0 or step == max_steps:
                row = measure(step)
                history.append(row)
                if row["mse"] < best["mse"]:
                    best, best_weights = row, network.get_weights()
                if verbose:
                    print(json.dumps(row), flush=True)
                if passed(best):
                    break
    network.set_weights(best_weights)
    predictions = np.asarray(network(inputs, training=False)).reshape(-1)
    source_files = ("train.npz", "train_audit.parquet", "summary.json", "feature_manifest.json", "preprocessing.json")
    source_sha256 = {name: _digest(data_dir / name) for name in source_files}
    record = dict(
        data_dir=str(data_dir), examples=examples, candidate_rows=len(candidates), candidate_rows_limit=candidate_rows,
        max_steps=max_steps, learning_rate=learning_rate, seed=seed, log_every=log_every,
        model_config=config, parameter_count=network.count_params(), optimizer="Adam",
        dropout=0.0, loss="unweighted full-batch MSE", training_forward_mode=False,
        loss_weights=dict(short_stint_weight=1.0, garbage_time_weight=1.0), threads=threads,
        backend=keras.backend.backend(), keras_version=keras.__version__, tensorflow_version=tf.__version__,
        mse_threshold=mse_threshold, max_error_threshold=max_error_threshold,
        source_sha256=source_sha256, source_partition="train", dev_or_test_read=False,
        selection="Unique effective float32 player-feature multisets, excluding reversed or identical matchups",
    )
    result = dict(
        status="passed" if passed(best) else "failed", passed=passed(best),
        diagnostic="Training-subset memorization only; not validation or generalization performance",
        examples=examples, initial_mse=history[0]["mse"], best_step=best["step"],
        steps_completed=completed_steps, best_mse=best["mse"], best_rmse=best["rmse"],
        best_mae=best["mae"], max_absolute_error=best["max_absolute_error"],
        criteria=dict(mse_at_most=mse_threshold, max_absolute_error_at_most=max_error_threshold),
        eligible_unique_pairs=selection.eligible_unique_pairs,
        skipped_identical_inputs=selection.skipped_identical_inputs,
        skipped_repeated_or_swapped_inputs=selection.skipped_repeated_or_swapped_inputs,
        target_counts=dict(negative=int((subset.target < 0).sum()), zero=int((subset.target == 0).sum()),
                           positive=int((subset.target > 0).sum())),
        trainable_home_advantage=float(np.asarray(network.get_layer("home_advantage").advantage)),
        parameter_count=network.count_params(), dev_or_test_read=False,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", record)
    _write_json(output_dir / "metrics.json", result)
    _write_csv(output_dir / "history.csv", history)
    selection_rows, prediction_rows = [], []
    for index, source_index in enumerate(selection.indices):
        first, second = selection.fingerprints[index]
        identity = dict(selection_index=index, source_array_index=int(source_index),
                        game_id=str(subset.game_ids[index]), stint_id=str(subset.stint_ids[index]),
                        game_date=str(subset.dates[index]), target=float(subset.target[index, 0]))
        selection_rows.append(dict(identity, home_input_sha256=first, away_input_sha256=second,
                                   duration_seconds=float(subset.metadata["duration_seconds"][index])))
        prediction_rows.append(dict(identity, prediction=float(predictions[index]),
                                    error=float(predictions[index] - subset.target[index, 0])))
    _write_csv(output_dir / "selection.csv", selection_rows)
    _write_csv(output_dir / "predictions.csv", prediction_rows)
    network.save(output_dir / "best.keras")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--candidate-rows", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mse-threshold", type=float, default=0.01)
    parser.add_argument("--max-error-threshold", type=float, default=0.5)
    args = parser.parse_args()
    result = run(args.data_dir, args.output_dir, examples=args.examples, max_steps=args.max_steps,
                 learning_rate=args.learning_rate, candidate_rows=args.candidate_rows, seed=args.seed,
                 log_every=args.log_every, mse_threshold=args.mse_threshold,
                 max_error_threshold=args.max_error_threshold, threads=args.threads)
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
