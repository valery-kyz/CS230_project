"""Test whether ridge can use observed teammate and opponent overlap."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference

from .run import ARMS, DATA, OUTPUT, SEEDS, verify_data


RIDGE_OVERLAP = OUTPUT / "ridge_overlap"
MODELS = ("ridge_tuned", "ridge_minutes_pairs", "ridge_overlap_pairs")
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0)
PAIR_COMPONENTS = 16
BLOCK_SIZE = 256


def fit_player_projection(data):
    """Fit a shared projection using only minute-weighted training profiles."""
    features = data.home.shape[-1]
    gram = np.zeros((features, features))
    feature_sum = np.zeros(features)
    mass = 0.0
    for profiles, weights in ((data.home, data.home_weights), (data.away, data.away_weights)):
        for start in range(0, len(data), BLOCK_SIZE):
            rows = profiles[start:start + BLOCK_SIZE].reshape(-1, features).astype(np.float64)
            share = weights[start:start + BLOCK_SIZE].ravel().astype(np.float64)
            weighted = rows * np.sqrt(share[:, None])
            gram += weighted.T @ weighted
            feature_sum += share @ rows
            mass += share.sum()
    center = feature_sum / mass
    covariance = gram / mass - np.outer(center, center)
    _, eigenvectors = np.linalg.eigh(covariance)
    return center, eigenvectors[:, -PAIR_COMPONENTS:].copy()


def normalized_edges(edges):
    return edges / edges.sum(axis=(1, 2), keepdims=True)


def designs(data, center, projection):
    """Build identical pair-product features with two definitions of court time."""
    matrices = {"ridge_tuned": roster_difference(data)}
    groups = MODELS[1:]
    width = projection.shape[1]
    triangle = np.triu_indices(width)
    strict = np.triu_indices(width, k=1)
    pair_features = {variant: np.empty((len(data), len(triangle[0]) + len(strict[0]))) for variant in groups}
    projected_center = center @ projection
    for start in range(0, len(data), BLOCK_SIZE):
        rows = slice(start, start + BLOCK_SIZE)
        home, away = (profiles[rows] @ projection - projected_center for profiles in (data.home, data.away))
        home_minutes, away_minutes = (minutes[rows] for minutes in (data.home_weights, data.away_weights))
        minute_edges = (home_minutes[:, :, None] * home_minutes[:, None, :],
                        away_minutes[:, :, None] * away_minutes[:, None, :],
                        home_minutes[:, :, None] * away_minutes[:, None, :])
        overlap_edges = tuple(getattr(data, name)[rows] for name in shared.GRAPHS)
        ht, at = home.swapaxes(1, 2), away.swapaxes(1, 2)
        for variant, edges in zip(groups, (minute_edges, overlap_edges)):
            home_edges, away_edges, cross_edges = map(normalized_edges, edges)
            teammates = ht @ home_edges @ home - at @ away_edges @ away
            opponents = ht @ cross_edges @ away
            pairs = pair_features[variant][rows]
            pairs[:, :len(triangle[0])] = teammates[:, triangle[0], triangle[1]]
            signed = opponents - opponents.swapaxes(1, 2)
            pairs[:, len(triangle[0]):] = signed[:, strict[0], strict[1]]
    for variant, pairs in pair_features.items():
        matrices[variant] = np.column_stack((matrices["ridge_tuned"], pairs))
    return matrices


def select_ridge(train, dev, train_target, dev_target):
    weight = np.ones(len(train_target))
    fits = {penalty: fit_ridge(train, train_target, weight, penalty, intercept=True) for penalty in PENALTIES}
    scores = {penalty: float(np.sqrt(np.mean((dev @ coef + bias - dev_target) ** 2)))
              for penalty, (coef, bias) in fits.items()}
    penalty = min(scores, key=scores.get)
    return fits[penalty], penalty, scores


def fit(data_dir, output, arm, seed):
    train = shared.load_split(data_dir, "train")
    dev = shared.load_split(data_dir, "dev")
    shared.disjoint({"train": train, "dev": dev})
    center, projection = fit_player_projection(train)
    output.mkdir(parents=True)
    np.savez(output / "player_projection.npz", center=center, projection=projection)
    train_design, dev_design = (designs(partition, center, projection) for partition in (train, dev))
    base_features = train.home.shape[-1]
    for variant in MODELS:
        fit_folder = output / variant
        fit_folder.mkdir()
        x_train, x_dev = train_design[variant], dev_design[variant]
        pair_scale = x_train[:, base_features:].std(axis=0)
        pair_scale[pair_scale < 1e-10] = 1.0
        x_train[:, base_features:] /= pair_scale
        x_dev[:, base_features:] /= pair_scale
        (coef, bias), penalty, dev_scores = select_ridge(x_train, x_dev, train.score, dev.score)
        train_mean = float(train.score.mean())
        np.savez(fit_folder / "best.npz", coefficient=coef, intercept=bias,
                 pair_scale=pair_scale, train_mean=train_mean)
        write_json(fit_folder / "config.json", dict(variant=variant, seed=seed, training_seasons=arm,
            data_dir=str(data_dir), penalty=penalty, validation_rmse_by_penalty=dev_scores,
            feature_count=x_train.shape[1], test_used_during_training=False))
        metrics = {}
        for split, partition, matrix in (("train", train, x_train), ("dev", dev, x_dev)):
            values = matrix @ coef + bias
            shared.save_predictions(fit_folder, split, partition, values, margins=True)
            metrics[split] = shared.baseline_metrics("ridge", values, partition.score, train_mean)
        write_json(fit_folder / "metrics.json", dict(splits=metrics, test_used_during_training=False))
        print(f"{arm}, seed {seed}, {variant}: dev RMSE {dev_scores[penalty]:.3f}, penalty {penalty:g}", flush=True)


def evaluate(data_dir, folder):
    test = shared.load_split(data_dir, "test")
    with np.load(folder / "player_projection.npz", allow_pickle=False) as projection:
        matrices = designs(test, projection["center"], projection["projection"])
    base_features = test.home.shape[-1]
    for variant, design in matrices.items():
        fit_folder = folder / variant
        with np.load(fit_folder / "best.npz", allow_pickle=False) as fitted:
            design[:, base_features:] /= fitted["pair_scale"]
            values = design @ fitted["coefficient"] + fitted["intercept"]
            metrics = shared.baseline_metrics("ridge", values, test.score, float(fitted["train_mean"]))
        shared.save_predictions(fit_folder, "test", test, values, margins=True)
        write_json(fit_folder / "test_metrics.json", metrics)


def run(data_dir=DATA, reference_dir=OUTPUT, output_dir=RIDGE_OVERLAP):
    data, reference, output = (Path(path).resolve() for path in (data_dir, reference_dir, output_dir))
    if output.exists():
        raise FileExistsError(f"Run in a fresh output directory: {output}")
    if data.is_relative_to(output) or output.is_relative_to(data) or reference.is_relative_to(output):
        raise ValueError("Keep the model outputs separate from the data and reference fits")
    counts, inputs = verify_data(data)
    original = shared.read(reference / "experiment_manifest.json")
    if counts != original["counts"] or inputs != original["input_sha256"]:
        raise ValueError("Require the matched Section 2.3 data")
    shared.check_frozen(reference)
    shared.check_frozen(reference / "baselines")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ridge-overlap-", dir=output.parent) as temp:
        staging = Path(temp) / "run"
        for arm in ARMS:
            for seed in SEEDS:
                name = Path(arm) / f"seed_{seed}"
                fit(data / name, staging / name, arm, seed)
        # Fit and select every model on train/validation before loading any test rows.
        for arm in ARMS:
            for seed in SEEDS:
                name = Path(arm) / f"seed_{seed}"
                evaluate(data / name, staging / name)
        for path, expected in inputs.items():
            if file_hash(Path(path)) != expected:
                raise ValueError(f"Prepared split changed during the experiment: {path}")
        write_json(staging / "experiment_manifest.json", dict(
            models=MODELS, counts=counts, seeds=SEEDS, penalties=PENALTIES, pair_components=PAIR_COMPONENTS,
            pair_feature_scale="Training standard deviation", selection_metric="Validation margin RMSE",
            input_sha256=inputs, source_sha256={str(Path(__file__)): file_hash(Path(__file__))}))
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--reference-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=RIDGE_OVERLAP)
    run(**vars(parser.parse_args()))
