"""Fit ridge and both actual-overlap winner models on one chronological split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference

from . import ridge_residual as residual
from .run import ROOT, OUTPUT


DATA_HISTORICAL = ROOT / "data_historical"
HISTORICAL = OUTPUT / "historical"
SEED = 42
ATTENTION = "cross_coplay"
ARM = "historical"


def fit_ridge_baseline(data, output):
    train, dev = (shared.load_split(data, split) for split in ("train", "dev"))
    shared.disjoint({"train": train, "dev": dev})
    coefficient, intercept = fit_ridge(roster_difference(train), train.score, np.ones(len(train)),
                                       residual.RIDGE_PENALTY, intercept=True)
    train_mean = float(train.score.mean())
    with TemporaryDirectory(prefix=".fitting-ridge-", dir=output.parent) as temp:
        stage = Path(temp) / "ridge"
        stage.mkdir()
        np.savez(stage / "best.npz", coefficient=coefficient, intercept=intercept, train_mean=train_mean)
        write_json(stage / "config.json", dict(variant="ridge", seed=SEED, data_dir=str(data), training_seasons=ARM,
            penalty=residual.RIDGE_PENALTY, test_used_during_training=False))
        metrics = {}
        for split, partition in (("train", train), ("dev", dev)):
            margin = roster_difference(partition) @ coefficient + intercept
            shared.save_predictions(stage, split, partition, margin, margins=True)
            metrics[split] = shared.baseline_metrics("ridge", margin, partition.score, train_mean)
        write_json(stage / "metrics.json", dict(splits=metrics, test_used_during_training=False))
        stage.rename(output)


def fit_attention(data, output):
    print("Training standalone actual-overlap attention", flush=True)
    with TemporaryDirectory(prefix=".fitting-attention-", dir=output.parent) as temp:
        stage = Path(temp) / "attention"
        result = shared.fit_one((SEED, ATTENTION, data, stage, False))
        config = shared.read(stage / "config.json")
        write_json(stage / "config.json", dict(config, training_seasons=ARM))
        write_json(stage / "metrics.json", dict(result, directory=str(output)))
        stage.rename(output)


def evaluate(data, output):
    shared.check_frozen(output)
    shared.configure_runtime("cpu", SEED, shared.SETTINGS["threads"])
    test = shared.load_split(data, "test")
    ridge, attention, hybrid = (output / name for name in ("ridge", ATTENTION, residual.VARIANT))
    with np.load(ridge / "best.npz", allow_pickle=False) as saved:
        margin = roster_difference(test) @ saved["coefficient"] + saved["intercept"]
        ridge_metrics = shared.baseline_metrics("ridge", margin, test.score, float(saved["train_mean"]))
    shared.save_predictions(ridge, "test", test, margin, margins=True)
    model = shared.restore(ATTENTION, attention / "best.pt")
    score = residual.attention_scores(model, test)
    shared.save_predictions(attention, "test", test, score)
    with np.load(hybrid / "ridge_offset.npz", allow_pickle=False) as base:
        reference_margin = residual.frozen_ridge(ridge, test, "test", base["coefficient"], base["intercept"])
        offset = reference_margin * base["logit_scale"]
    correction = residual.attention_scores(shared.restore(ATTENTION, hybrid / "best.pt"), test)
    hybrid_metrics = residual.save_predictions(hybrid, "test", test, offset, correction)
    for folder, metrics in ((ridge, ridge_metrics), (attention, shared.probability_metrics(score, test.score)),
                            (hybrid, hybrid_metrics)):
        write_json(folder / "test_metrics.json", metrics)
        print(f"Test {folder.name}: {metrics['accuracy']:.2%} winner accuracy", flush=True)
    shared.check_frozen(output)


def run(data_dir=DATA_HISTORICAL, output_dir=HISTORICAL):
    data, output = (Path(path).resolve() for path in (data_dir, output_dir))
    if output.is_relative_to(data) or data.is_relative_to(output):
        raise ValueError("Keep the historical models separate from their inputs")
    split = shared.read(data / "split_manifest.json")
    dates = split["split_dates"]
    if not dates["train"]["max"] < dates["dev"]["min"] <= dates["dev"]["max"] < dates["test"]["min"]:
        raise ValueError("Training, validation and test dates must be strictly ordered")
    prepared = {str(data / filename): digest for filename, digest in split["output_sha256"].items()}
    sources = [Path(__file__), Path(residual.__file__), Path(shared.__file__)]
    sources.extend(shared.REPOSITORY_ROOT / filename for filename in shared.OLD_SOURCES)
    hashes = {**prepared, **{str(path): file_hash(path) for path in sources}}
    for name, expected in hashes.items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"Prepared file or source differs: {name}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=SEED, settings=shared.SETTINGS, split_game_counts=split["split_game_counts"],
                    split_dates=dates, input_and_source_sha256=hashes)
    marker = output / "experiment_manifest.json"
    if marker.exists() and shared.read(marker) != manifest:
        raise ValueError("Resume requires the same inputs, sources and settings")
    write_json(marker, manifest)

    ridge, attention, hybrid = (output / name for name in ("ridge", ATTENTION, residual.VARIANT))
    if not ridge.exists():
        fit_ridge_baseline(data, ridge)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        standalone_job = pool.submit(fit_attention, data, attention) if not attention.exists() else None
        correction_job = pool.submit(residual.fit, data, ridge, hybrid, ARM, SEED)
        correction_job.result()
        if standalone_job is not None:
            standalone_job.result()
    for name, expected in hashes.items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"Input or source changed during training: {name}")
    frozen = output / "frozen_models.json"
    if not frozen.exists():
        files = [*(ridge / name for name in ("best.npz", "config.json", "metrics.json", "train_predictions.npz",
                                             "dev_predictions.npz")),
                 *(attention / name for name in residual.FIT_FILES if name != "ridge_offset.npz"),
                 *(hybrid / name for name in residual.FIT_FILES)]
        write_json(frozen, dict(runs=3, files_sha256={str(path): file_hash(path) for path in files}))
    evaluate(data, output)
    from .historical_report import write_report
    write_report(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_HISTORICAL)
    parser.add_argument("--output-dir", type=Path, default=HISTORICAL)
    run(**vars(parser.parse_args()))
