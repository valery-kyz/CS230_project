"""Fit simple winner baselines on the frozen three- and six-season comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json
from .run import ARMS, DATA, OUTPUT, SEEDS, verify_data


BASELINES = OUTPUT / "baselines"


def fit_constant(logistic_row, folder, seed):
    logistic = Path(logistic_row["directory"])
    config = shared.read(logistic / "config.json")
    fraction = config["training_home_win_fraction"]
    logit = np.log(fraction / (1 - fraction))
    folder.mkdir()
    np.savez(folder / "best.npz", logit=logit)
    write_json(folder / "config.json", dict(variant="constant", seed=seed,
        data_dir=config["data_dir"], training_home_win_fraction=fraction,
        fit_partition="train", test_used_during_training=False))
    measured = dict(variant="constant", seed=seed, parameters=1, directory=str(folder), splits={})
    for split in ("train", "dev"):
        name = f"{split}_predictions.npz"
        with np.load(logistic / name, allow_pickle=False) as saved:
            predictions = {key: saved[key] for key in ("game_ids", "source_indices", "target_margin")}
        scores = predictions["target_margin"]
        logits = np.full(len(scores), logit)
        np.savez(folder / name, **predictions, logits=logits)
        measured["splits"][split] = shared.probability_metrics(logits, scores)
    return measured


def fit(data, folder, arm, seed):
    names = ("mean_pool", f"ridge_seed{seed}", f"logistic_seed{seed}", "constant")
    if folder.exists():
        return [shared.read(folder / name / "metrics.json") for name in names]
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fitting-", dir=folder.parent) as tmp:
        stage = Path(tmp) / "run"
        print(f"Fitting baselines for {arm}, seed {seed}", flush=True)
        rows = shared.fit_baselines(data, stage, seed)
        rows.append(fit_constant(rows[1], stage / "constant", seed))
        rows.append(shared.fit_one((seed, "mean_pool", data, stage / "mean_pool", False)))
        for row in rows:
            child = Path(row["directory"])
            row["directory"] = str(folder / child.name)
            write_json(child / "metrics.json", row)
        stage.rename(folder)
    return rows


def evaluate(data_root, output):
    shared.check_frozen(output)
    for seed in SEEDS:
        shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
        test = shared.load_split(data_root / "recent_only" / f"seed_{seed}", "test")
        design = shared.margin_api.roster_difference(test)
        for arm in ARMS:
            folder = output / arm / f"seed_{seed}"
            for variant, name in (("ridge", f"ridge_seed{seed}"), ("logistic", f"logistic_seed{seed}"),
                                  ("constant", "constant"), ("mean_pool", "mean_pool")):
                path = folder / name
                if variant == "mean_pool":
                    values = shared.predict(shared.restore(variant, path / "best.pt"), test, variant)
                else:
                    with np.load(path / "best.npz", allow_pickle=False) as saved:
                        if variant == "constant":
                            values = np.full(len(test), float(saved["logit"]))
                        else:
                            values = design @ saved["coefficient"] + saved["intercept"]
                if variant == "ridge":
                    with np.load(path / "train_predictions.npz", allow_pickle=False) as train:
                        train_mean = float(train["target_margin"].mean())
                    scores = shared.baseline_metrics(variant, values, test.score, train_mean)
                else:
                    scores = shared.probability_metrics(values, test.score)
                shared.save_predictions(path, "test", test, values, margins=variant == "ridge")
                write_json(path / "test_metrics.json", scores)
                print(f"Test {arm} seed {seed} {variant} accuracy {scores['accuracy']:.2%}", flush=True)
    shared.check_frozen(output)


def run(data_dir=DATA, reference=OUTPUT, output_dir=BASELINES, workers=3):
    data, reference, output = (Path(path).resolve() for path in (data_dir, reference, output_dir))
    if output.is_relative_to(data) or data.is_relative_to(output) or reference.is_relative_to(output):
        raise ValueError("Use a dedicated baseline output folder")
    counts, hashes = verify_data(data)
    original = shared.read(reference / "experiment_manifest.json")
    if counts != original["counts"] or hashes != original["input_sha256"] or original["settings"] != shared.SETTINGS:
        raise ValueError("Require the exact matched source inputs and training settings")
    shared.check_frozen(reference)
    overlap_predictions = [reference / arm / f"seed_{seed}" / f"{split}_predictions.npz"
                           for arm in ARMS for seed in SEEDS for split in ("dev", "test")]
    protected = {str(path): file_hash(path) for path in overlap_predictions}
    sources = {str(path): file_hash(path) for path in (Path(__file__), Path(shared.__file__))}
    plan = dict(counts=counts, input_sha256=hashes, settings=shared.SETTINGS, reference_sha256=protected,
                source_sha256=sources, seeds=list(SEEDS))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "experiment_manifest.json"
    if marker.exists() and shared.read(marker) != plan:
        raise ValueError("Prepared data, references, or baseline code changed")
    write_json(marker, plan)

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(fit, data / arm / f"seed_{seed}", output / arm / f"seed_{seed}", arm, seed)
                for seed in SEEDS for arm in ARMS]
        rows = [row for job in as_completed(jobs) for row in job.result()]
    if not (output / "frozen_models.json").exists():
        shared.freeze(output, sorted(rows, key=lambda row: row["directory"]))
    evaluate(data, output)
    shared.check_frozen(reference)
    for name, expected in (hashes | protected | sources).items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"Input, source, or saved overlap result changed: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(workers=parser.parse_args().workers)
