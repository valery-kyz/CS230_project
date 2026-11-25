"""Reproduce the retrospective comparison with only player-profile timing changed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.whole_game_identity_ablation.report import _difference, _mean_sd, _summaries
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons import ridge_residual as ridge
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference
from whole_game.models.win_model import load_model

from . import profile_only_data as data
from .report import MODELS, load_run


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
PROTOCOLS = ("chronological", "shuffled")
CELLS = {"opening_actual": "Previous-season profiles", "final_actual": "Original same-season profiles"}
ARMS = ("standalone", "hybrid")
THREADS = {"standalone": 1, "hybrid": 2}


def fit_attention(arm, seed, train, dev, base, folder):
    shared.configure_runtime("cpu", seed, THREADS[arm])
    model = shared.new_model("cross_coplay", train.score)
    if arm == "hybrid":
        with torch.no_grad():
            model.backbone.scorer[-1].weight.zero_()
            model.backbone.scorer[-1].bias.zero_()
            model.backbone.home_bias.zero_()
    with TemporaryDirectory(prefix=f".{arm}-", dir=folder) as tmp:
        stage = Path(tmp)
        with (folder / f"{arm}_training.log").open("w") as log, redirect_stdout(log):
            if arm == "standalone":
                history = shared.win_api.fit(model, train, dev, stage, architecture="attention",
                                            seed=seed, settings=shared.SETTINGS)
            else:
                history = ridge.fit_attention(model, {"train": train, "dev": dev}, base, stage, seed)
        (stage / "best.pt").replace(folder / f"{arm}.pt")
    best = min(history, key=lambda row: row["dev_log_loss"])
    result = dict(best_epoch=best["epoch"], history=history,
                  parameter_count=sum(value.numel() for value in model.parameters()))
    write_json(folder / f"{arm}_fit.json", result)
    print(f"{folder.parent.parent.name} {folder.parent.name} seed {seed} {arm} "
          f"best validation log loss {best['dev_log_loss']:.5f}", flush=True)
    return result


def save_predictions(folder, split, games):
    with np.load(folder / "ridge.npz", allow_pickle=False) as saved:
        score = saved["logit_scale"] * (roster_difference(games) @ saved["coefficient"] + saved["intercept"])
    scores = {}
    for arm in ARMS:
        torch.set_num_threads(THREADS[arm])
        correction = ridge.attention_scores(load_model(folder / f"{arm}.pt"), games)
        scores[arm] = correction if arm == "standalone" else score + correction
    np.savez_compressed(folder / f"{split}_predictions.npz", ridge=score, **scores,
                        game_ids=games.audit.game_id.to_numpy(dtype=str),
                        source_indices=games.source_indices, target_margin=games.score)


def fit_seed(protocol, seed, inputs, folder):
    train, dev = (data.load_split(inputs, split) for split in ("train", "dev"))
    shared.disjoint({"train": train, "dev": dev})
    if protocol == "chronological" and train.audit.game_date.max() >= dev.audit.game_date.min():
        raise ValueError("Chronological training dates must precede validation")
    folder.mkdir(parents=True, exist_ok=True)
    design = roster_difference(train)
    train_score, folds = ridge.crossfit_ridge(design, train.score, seed)
    scale = ridge.win_scale(train_score, train.score > 0)
    coef, intercept = fit_ridge(design, train.score, np.ones(len(train)),
                               ridge.RIDGE_PENALTY, intercept=True)
    base = {"train": scale * train_score, "dev": scale * (roster_difference(dev) @ coef + intercept)}
    np.savez(folder / "ridge.npz", coefficient=coef, intercept=intercept, logit_scale=scale, fold_ids=folds)
    variants = {}
    for arm in ARMS:
        metadata = folder / f"{arm}_fit.json"
        variants[arm] = (shared.read(metadata) if metadata.is_file() and (folder / f"{arm}.pt").is_file()
                         else fit_attention(arm, seed, train, dev, base, folder))
    save_predictions(folder, "dev", dev)
    write_json(folder / "fit.json", dict(protocol=protocol, seed=seed, variants=variants,
               test_used_during_training=False))


def write_report(output):
    lines = [
        "# Previous-season profiles in the original co-play pipeline", "",
        "The experiment retains the original observed rosters, official minute weights, stint overlap, "
        "game split assignments, 507-feature layout, and training recipes. The oldest season is excluded "
        "from both conditions because the previous regular season is unavailable. Each remaining game "
        "uses either its archived same-season profile or a profile from the previous regular season.", "",
    ]
    results = {}
    for protocol in PROTOCOLS:
        results[protocol] = {}
        runs, rows, ids = {cell: [] for cell in CELLS}, {cell: [] for cell in CELLS}, []
        fixed = {}
        for seed in SEEDS:
            reference = fixed if protocol == "chronological" else {}
            for cell in CELLS:
                path = output / protocol / cell / f"seed_{seed}"
                data_run, predictions = load_run(path, seed, reference)
                runs[cell].append(data_run)
                rows[cell].append(predictions["test"])
            ids.append(reference["test"][0])
        ids = np.concatenate(ids)
        summary = {cell: _summaries(variants, MODELS) for cell, variants in runs.items()}
        effects = {}
        for arm in MODELS:
            delta = np.concatenate([opening[arm] - final[arm] for opening, final in
                                    zip(rows["opening_actual"], rows["final_actual"])])
            effects[arm] = dict(difference=dict(zip(METRICS, delta.mean(axis=0).tolist())),
                                bootstrap=clustered_intervals(ids, delta))
        results[protocol] = dict(unique_test_games=int(np.unique(ids).size), summary=summary,
                                 paired_test=effects, runs=runs)
        lines.extend([
            f"## {protocol.title()}", "",
            f"{np.unique(ids).size:,} distinct test games across three seeds.", "",
            "| Model | Same-season accuracy | Previous-season accuracy | Accuracy change (pp) | "
            "Same-season log loss | Previous-season log loss |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for arm, name in MODELS.items():
            final, opening = (summary[cell]["test"][arm] for cell in ("final_actual", "opening_actual"))
            lines.append(f"| {name} | {_mean_sd(final['accuracy'], percent=True)} | "
                         f"{_mean_sd(opening['accuracy'], percent=True)} | "
                         f"{_difference(effects[arm], 'accuracy', 100, 2)} | "
                         f"{_mean_sd(final['log_loss'])} | {_mean_sd(opening['log_loss'])} |")
        lines.append("")
    lines.append("Accuracy intervals resample matched whole games and group repeated seeds by game.")
    write_json(output / "metrics.json", results)
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return results


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    sources = (Path(__file__), Path(data.__file__), Path(shared.__file__), Path(ridge.__file__),
               Path(shared.win_api.__file__))
    specification = dict(seeds=list(SEEDS), settings=shared.SETTINGS, threads=THREADS,
                         source_sha256={str(path): file_hash(path) for path in sources})
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires identical sources and training settings")
    write_json(manifest, specification)
    files = data.prepare(output / "data", SEEDS)
    jobs = [(protocol, seed, source, output / protocol / cell / f"seed_{seed}")
            for protocol, cells in files.items() for cell, by_seed in cells.items()
            for seed, source in by_seed.items()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, *job) for job in jobs]
        for task in tasks:
            task.result()
    freeze = output / "frozen_models.json"
    if not freeze.exists():
        names = ("fit.json", "ridge.npz", "standalone.pt", "hybrid.pt", "dev_predictions.npz")
        write_json(freeze, dict(files_sha256={str(folder / name): file_hash(folder / name)
                                             for _, _, _, folder in jobs for name in names}))
    shared.check_frozen(output)
    for protocol, _, inputs, folder in jobs:
        test = data.load_split(inputs, "test")
        for split in ("train", "dev"):
            preceding = data.read_audit(inputs, split)
            if set(preceding.game_id) & set(test.audit.game_id):
                raise ValueError("Test games cross partitions")
            if protocol == "chronological" and preceding.game_date.max() >= test.audit.game_date.min():
                raise ValueError("Chronological test dates must follow the other partitions")
        save_predictions(folder, "test", test)
    shared.check_frozen(output)
    write_report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "profile_only")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
