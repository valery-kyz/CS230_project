"""Compare recent-only and six-season training on matched recent held-out games."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
ARMS = ("recent_only", "all_six")
SEEDS = (42, 43, 44)
RECENT_SEASONS = {"2023-24", "2024-25", "2025-26"}
OLDER_SEASONS = {"2020-21", "2021-22", "2022-23"}
VARIANT = "cross_coplay"


def verify_data(data_root):
    counts = {}
    hashes = {}
    for seed in SEEDS:
        folders = {arm: data_root / arm / f"seed_{seed}" for arm in ARMS}
        assignments = {}
        for arm, folder in folders.items():
            assignments[arm] = {}
            for split in ("train", "dev", "test"):
                audit = pd.read_parquet(folder / f"{split}_audit.parquet", columns=["game_id", "season"])
                if audit.game_id.isna().any() or audit.game_id.duplicated().any():
                    raise ValueError(f"Duplicate or missing game identity in {folder}/{split}")
                assignments[arm][split] = audit.set_index("game_id").season
                for name in (f"{split}.npz", f"{split}_audit.parquet", f"{split}_source_indices.npy"):
                    path = folder / name
                    hashes[str(path)] = file_hash(path)
            combined = pd.concat(assignments[arm].values())
            if combined.index.has_duplicates:
                raise ValueError(f"Game appears in multiple splits: {folder}")
            path = folder / "preprocessing.json"
            hashes[str(path)] = file_hash(path)

        recent, expanded = (assignments[arm] for arm in ARMS)
        if (set(recent["train"]) != RECENT_SEASONS
                or set(expanded["train"]) != RECENT_SEASONS | OLDER_SEASONS
                or not recent["train"].sort_index().equals(
                    expanded["train"].loc[expanded["train"].isin(RECENT_SEASONS)].sort_index())):
            raise ValueError(f"Training comparison must add just the older games for seed {seed}")
        for split in ("dev", "test"):
            if not set(recent[split]) <= RECENT_SEASONS:
                raise ValueError(f"Held-out {split} games must be recent for seed {seed}")
        names = ["preprocessing.json"]
        for split in ("dev", "test"):
            names.extend((f"{split}.npz", f"{split}_audit.parquet", f"{split}_source_indices.npy"))
        for name in names:
            if hashes[str(folders[ARMS[0]] / name)] != hashes[str(folders[ARMS[1]] / name)]:
                raise ValueError(f"{name} differs across arms for seed {seed}")
        counts[str(seed)] = {arm: {split: len(rows) for split, rows in splits.items()}
                             for arm, splits in assignments.items()}
    return counts, hashes


def fit(data_dir, output, arm, seed):
    if output.exists():
        config = shared.read(output / "config.json")
        if (config["training_seasons"] != arm or config["seed"] != seed
                or config["variant"] != VARIANT or config["settings"] != shared.SETTINGS
                or config["data_dir"] != str(data_dir)):
            raise ValueError(f"Existing fit differs from this comparison: {output}")
        return shared.read(output / "metrics.json")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {arm}, seed {seed}", flush=True)
    with TemporaryDirectory(prefix=".fitting-", dir=output.parent) as tmp:
        staging = Path(tmp) / "run"
        result = shared.fit_one((seed, VARIANT, data_dir, staging, False))
        config = shared.read(staging / "config.json")
        write_json(staging / "config.json", dict(config, training_seasons=arm))
        result["directory"] = str(output)
        write_json(staging / "metrics.json", result)
        staging.rename(output)
    return result


def evaluate(data_root, output):
    shared.check_frozen(output)
    for seed in SEEDS:
        shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
        test = shared.load_split(data_root / "recent_only" / f"seed_{seed}", "test")
        for arm in ARMS:
            folder = output / arm / f"seed_{seed}"
            model = shared.restore(VARIANT, folder / "best.pt")
            logits = shared.predict(model, test, VARIANT, batch_size=shared.SETTINGS["batch_size"])
            measured = shared.probability_metrics(logits, test.score)
            shared.save_predictions(folder, "test", test, logits)
            write_json(folder / "test_metrics.json", measured)
            print(f"Test {arm}, seed {seed}, accuracy {measured['accuracy']:.2%}, "
                  f"log loss {measured['log_loss']:.6f}", flush=True)
    shared.check_frozen(output)


def run(data_dir=DATA, output_dir=OUTPUT, workers=3):
    data_root, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output.is_relative_to(data_root) or data_root.is_relative_to(output):
        raise ValueError("Keep model outputs and prepared inputs separate")
    counts, input_hashes = verify_data(data_root)
    sources = [Path(__file__), ROOT / "prepare.py", Path(shared.__file__)]
    sources.extend(shared.REPOSITORY_ROOT / filename for filename in shared.OLD_SOURCES)
    source_hashes = {str(path): file_hash(path) for path in sources}
    manifest = dict(variant=VARIANT, settings=shared.SETTINGS, seeds=list(SEEDS), counts=counts,
                    source_sha256=source_hashes, input_sha256=input_hashes,
                    interpretation="Retrospective with season-end profiles and actual full-game overlap")
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "experiment_manifest.json"
    if marker.exists() and shared.read(marker) != manifest:
        raise ValueError("Resume settings, source, or prepared data differ")
    write_json(marker, manifest)

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit, data_root / arm / f"seed_{seed}", output / arm / f"seed_{seed}", arm, seed)
                 for seed in SEEDS for arm in ARMS]
        rows = [task.result() for task in as_completed(tasks)]

    for filename, expected in {**source_hashes, **input_hashes}.items():
        if file_hash(Path(filename)) != expected:
            raise ValueError(f"Source or input changed during training: {filename}")
    if (output / "frozen_models.json").exists():
        shared.check_frozen(output)
    else:
        shared.freeze(output, sorted(rows, key=lambda row: row["directory"]))
    evaluate(data_root, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
