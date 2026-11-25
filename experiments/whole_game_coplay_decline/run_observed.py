"""Compare profile timing with all rotation inputs derived from observed stints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from experiments.whole_game_identity_ablation.report import _difference, _mean_sd, _summaries
from experiments.whole_game_opening_profiles import run as models
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals
from model.common import file_hash, write_json

from . import observed_data
from .report import MODELS, load_run


ROOT = Path(__file__).resolve().parent
TIMINGS = {"opening_actual": "Previous-season profiles", "final_actual": "Same-season final profiles"}


def write_report(output, protocols, seeds):
    results = {}
    lines = [
        "# Profile timing with observed stint rotations", "",
        "Both conditions use actual participating players and stint-derived minutes and teammate and "
        "opponent overlap. Each model uses the same games within its split and seed. The 507 player "
        "features differ only in the season used for the snapshot. The normalization and "
        "missing-profile fallback for each snapshot are fitted on the corresponding training rosters.", "",
    ]
    for protocol in protocols:
        rows = {cell: [] for cell in TIMINGS}
        runs = {cell: [] for cell in TIMINGS}
        ids = []
        fixed = {}
        for seed in seeds:
            reference = fixed if protocol == "chronological" else {}
            for cell in TIMINGS:
                run, predictions = load_run(output / protocol / cell / f"seed_{seed}", seed, reference)
                runs[cell].append(run)
                rows[cell].append(predictions["test"])
            ids.append(reference["test"][0])
        ids = np.concatenate(ids)
        summary = {cell: _summaries(variants, MODELS) for cell, variants in runs.items()}
        paired = {}
        for arm in MODELS:
            differences = np.concatenate([
                current[arm] - previous[arm] for current, previous in
                zip(rows["final_actual"], rows["opening_actual"])
            ])
            paired[arm] = dict(difference=dict(zip(METRICS, differences.mean(axis=0).tolist())),
                               bootstrap=clustered_intervals(ids, differences))
        results[protocol] = dict(unique_test_games=int(np.unique(ids).size), runs=runs, summary=summary,
                                 paired_test=paired)
        heading = "Chronological" if protocol == "chronological" else "Shuffled whole games"
        lines.extend([
            f"## {heading}", "",
            f"{np.unique(ids).size:,} distinct test games across seeds {', '.join(map(str, seeds))}.", "",
            "| Profiles | Model | Validation log loss | Test winner accuracy | Test log loss |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for cell, title in TIMINGS.items():
            for arm, label in MODELS.items():
                dev, test = (summary[cell][split][arm] for split in ("dev", "test"))
                lines.append(f"| {title} | {label} | {_mean_sd(dev['log_loss'])} | "
                             f"{_mean_sd(test['accuracy'], percent=True)} | {_mean_sd(test['log_loss'])} |")
        lines.extend([
            "", "Paired difference from previous-season to same-season final profiles. The 95% "
            "intervals resample whole games and keep seed predictions for the same game together.", "",
            "| Model | Accuracy change (pp) | Log-loss change |",
            "| --- | ---: | ---: |",
        ])
        for arm, label in MODELS.items():
            effect = paired[arm]
            lines.append(f"| {label} | {_difference(effect, 'accuracy', 100, 2)} | "
                         f"{_difference(effect, 'log_loss', 1, 4)} |")
        lines.append("")
    write_json(output / "metrics.json", results)
    (output / "RESULTS.md").write_text("\n".join(lines))
    return results


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    specification = dict(seeds=list(models.SEEDS), cells=list(TIMINGS), rotation_source="actual stints",
                         source_sha256={str(path): file_hash(path) for path in
                                       (Path(__file__), Path(observed_data.__file__), Path(models.__file__))})
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires identical sources and inputs")
    write_json(manifest, specification)
    data = observed_data.prepare_observed(output / "data", models.SEEDS)
    jobs = [(protocol, seed, folder, output / protocol / cell / f"seed_{seed}")
            for protocol, cells in data.items() for cell, datasets in cells.items()
            for seed, folder in datasets.items()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [pool.submit(models.fit_seed, *job) for job in jobs]
        for result in results:
            result.result()

    freeze = output / "frozen_models.json"
    if not freeze.exists():
        names = ("fit.json", "ridge.npz", "standalone.pt", "hybrid.pt", "dev_predictions.npz")
        write_json(freeze, dict(files_sha256={str(run_dir / name): file_hash(run_dir / name)
                                             for _, _, _, run_dir in jobs for name in names}))
    shared.check_frozen(output)
    torch.set_num_threads(models.SETTINGS.threads)
    for protocol, _, folder, run_dir in jobs:
        models.evaluate_seed(protocol, folder, run_dir)
    shared.check_frozen(output)
    write_report(output, data, models.SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "observed_rotations")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
