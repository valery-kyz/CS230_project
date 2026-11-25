"""Add teammate and opponent overlap interactions to the matched profile-only ridge."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons import ridge_overlap as pairs
from experiments.whole_game_training_seasons import ridge_residual as ridge
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference

from . import profile_only_data as data


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "outputs" / "profile_only"
PROTOCOLS = ("chronological", "shuffled")
CELLS = ("opening_actual", "final_actual")
SEEDS = (42, 43, 44)
PAIR_ARMS = ("ridge_minutes_pairs", "ridge_overlap_pairs")


def designs(games, center, projection):
    """Pool profile products with identical features and two definitions of overlap."""
    count = len(games)
    baseline = roster_difference(games)
    width = projection.shape[1]
    symmetric = np.triu_indices(width)
    antisymmetric = np.triu_indices(width, k=1)
    boundary = len(symmetric[0])
    values = {arm: np.empty((count, width * width)) for arm in PAIR_ARMS}
    off_diagonal = 1. - np.eye(games.home.shape[1])
    projected_center = center @ projection
    for start in range(0, count, pairs.BLOCK_SIZE):
        rows = slice(start, start + pairs.BLOCK_SIZE)
        home = games.home[rows] @ projection - projected_center
        away = games.away[rows] @ projection - projected_center
        hm, am = games.home_weights[rows], games.away_weights[rows]
        expected = (hm[:, :, None] * hm[:, None, :], am[:, :, None] * am[:, None, :],
                    hm[:, :, None] * am[:, None, :])
        actual = tuple(getattr(games, key)[rows] for key in shared.GRAPHS)
        for arm, (hh, aa, ha) in zip(PAIR_ARMS, (expected, actual)):
            hh, aa, ha = map(pairs.normalized_edges, (hh * off_diagonal, aa * off_diagonal, ha))
            teammates = home.transpose(0, 2, 1) @ hh @ home - away.transpose(0, 2, 1) @ aa @ away
            opponents = home.transpose(0, 2, 1) @ ha @ away
            values[arm][rows, :boundary] = teammates[:, symmetric[0], symmetric[1]]
            values[arm][rows, boundary:] = (opponents - opponents.transpose(0, 2, 1))[
                :, antisymmetric[0], antisymmetric[1]]
    return baseline, values


def locations(output, protocol, cell, seed):
    relative = Path(protocol) / cell / f"seed_{seed}"
    prepared = REFERENCE / "data" / protocol / cell
    if protocol == "shuffled":
        prepared /= f"seed_{seed}"
    return prepared, REFERENCE / relative, output / relative


def save_predictions(games, split, matrices, reference, output):
    baseline, pair_features = matrices
    with np.load(reference / "ridge.npz", allow_pickle=False) as saved:
        margin = baseline @ saved["coefficient"] + saved["intercept"]
        score = saved["logit_scale"] * margin
    ids = games.audit.game_id.to_numpy(dtype=str)
    with np.load(reference / f"{split}_predictions.npz", allow_pickle=False) as saved:
        for key, expected in (("game_ids", ids), ("source_indices", games.source_indices),
                              ("target_margin", games.score)):
            np.testing.assert_array_equal(saved[key], expected)
        np.testing.assert_allclose(score, saved["ridge"], atol=1e-9, rtol=1e-10)
    predictions = {"ridge": score, "margin_ridge": margin}
    for arm, extra in pair_features.items():
        with np.load(output / f"{arm}.npz", allow_pickle=False) as saved:
            joint = np.column_stack((baseline, extra / saved["pair_scale"]))
            margin = joint @ saved["coefficient"] + saved["intercept"]
            predictions.update({arm: saved["logit_scale"] * margin, f"margin_{arm}": margin})
    np.savez_compressed(output / f"{split}_predictions.npz", game_ids=ids,
                        source_indices=games.source_indices, target_margin=games.score, **predictions)


def fit(output, protocol, cell, seed):
    prepared, reference, folder = locations(output, protocol, cell, seed)
    train, dev = (data.load_split(prepared, split) for split in ("train", "dev"))
    shared.disjoint({"train": train, "dev": dev})
    folder.mkdir(parents=True, exist_ok=True)
    center, projection = pairs.fit_player_projection(train)
    np.savez(folder / "projection.npz", center=center, projection=projection)
    baseline, extras = designs(train, center, projection)
    with np.load(reference / "ridge.npz", allow_pickle=False) as saved:
        reference_folds = saved["fold_ids"]
    for arm, extra in extras.items():
        scale = extra.std(axis=0)
        scale[scale < 1e-10] = 1.
        design = np.column_stack((baseline, extra / scale))
        oof, fold_ids = ridge.crossfit_ridge(design, train.score, seed)
        np.testing.assert_array_equal(fold_ids, reference_folds)
        logit_scale = ridge.win_scale(oof, train.score > 0)
        coef, intercept = fit_ridge(design, train.score, np.ones(len(train)),
                                   ridge.RIDGE_PENALTY, intercept=True)
        np.savez(folder / f"{arm}.npz", coefficient=coef, intercept=intercept,
                 pair_scale=scale, logit_scale=logit_scale)
    save_predictions(dev, "dev", designs(dev, center, projection), reference, folder)
    write_json(folder / "fit.json", dict(protocol=protocol, seed=seed, cell=cell,
               ridge_penalty=ridge.RIDGE_PENALTY, components=pairs.PAIR_COMPONENTS,
               test_used_during_training=False))
    print(f"{protocol} {cell} seed {seed}: fitted both pair models", flush=True)


def evaluate(output, protocol, cell, seed):
    prepared, reference, folder = locations(output, protocol, cell, seed)
    test = data.load_split(prepared, "test")
    for split in ("train", "dev"):
        if set(test.audit.game_id) & set(data.read_audit(prepared, split).game_id):
            raise ValueError("Test games cross partitions")
    with np.load(folder / "projection.npz", allow_pickle=False) as saved:
        matrices = designs(test, saved["center"], saved["projection"])
    save_predictions(test, "test", matrices, reference, folder)


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shared.check_frozen(REFERENCE)
    sources = (Path(__file__), Path(pairs.__file__), Path(data.__file__), REFERENCE / "frozen_models.json")
    manifest = output / "experiment.json"
    config = dict(seeds=list(SEEDS), ridge_penalty=ridge.RIDGE_PENALTY, components=pairs.PAIR_COMPONENTS,
                  source_sha256={str(path): file_hash(path) for path in sources})
    if manifest.exists() and shared.read(manifest) != config:
        raise ValueError("Resume requires identical sources")
    write_json(manifest, config)
    jobs = [(output, protocol, cell, seed) for protocol in PROTOCOLS for cell in CELLS for seed in SEEDS]
    checkpoint_names = ("projection.npz", "fit.json", "dev_predictions.npz",
                        *(f"{arm}.npz" for arm in PAIR_ARMS))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = []
        for job in jobs:
            folder = locations(*job)[2]
            if any(not (folder / name).is_file() for name in checkpoint_names):
                tasks.append(pool.submit(fit, *job))
        for task in tasks:
            task.result()
    freeze = output / "frozen_models.json"
    if not freeze.exists():
        files = [locations(*job)[2] / name for job in jobs for name in checkpoint_names]
        write_json(freeze, dict(files_sha256={str(path): file_hash(path) for path in files}))
    shared.check_frozen(output)
    for job in jobs:
        evaluate(*job)
    shared.check_frozen(output)
    from .ridge_pair_report import write_report
    write_report(output, SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "profile_only_ridge_pairs")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
