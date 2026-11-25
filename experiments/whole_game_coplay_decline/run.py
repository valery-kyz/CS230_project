"""Separate the effects of player-profile timing and rotation inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import torch

from experiments.whole_game_opening_profiles import run as opening
from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json

from . import archive, data


ROOT = Path(__file__).resolve().parent
CONTROL = "opening_projected"


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shared.check_frozen(archive.OPENING)
    sources = (Path(__file__), Path(data.__file__), Path(opening.__file__),
               archive.OPENING / "frozen_models.json", archive.OPENING / "experiment.json")
    manifest = output / "experiment.json"
    specification = dict(protocol="chronological", seeds=list(opening.SEEDS),
                         sources={str(path): file_hash(path) for path in sources})
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires matching sources and baseline checkpoints")
    write_json(manifest, specification)
    archive.compare(output, opening.SEEDS)
    inputs = data.prepare_all(output / "data")
    outputs = {cell: output / cell for cell in inputs if cell != CONTROL}
    outputs[CONTROL] = archive.OPENING / "chronological"
    jobs = [(folder, outputs[cell] / f"seed_{seed}", seed) for cell, folder in inputs.items()
            if cell != CONTROL for seed in opening.SEEDS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(opening.fit_seed, "chronological", seed, folder, run_dir)
                 for folder, run_dir, seed in jobs]
        for task in tasks:
            task.result()

    freeze = output / "frozen_models.json"
    if not freeze.exists():
        names = ("fit.json", "dev_predictions.npz", "ridge.npz", "standalone.pt", "hybrid.pt")
        write_json(freeze, dict(files_sha256={str(run_dir / name): file_hash(run_dir / name)
                                             for _, run_dir, _ in jobs for name in names}))
    shared.check_frozen(output)
    torch.set_num_threads(opening.SETTINGS.threads)
    for folder, run_dir, _ in jobs:
        opening.evaluate_seed("chronological", folder, run_dir)
    shared.check_frozen(output)
    from .report import write_report
    write_report(output, outputs, opening.SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "chronological")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
