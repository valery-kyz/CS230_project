"""Fit the Section 2.2 attention variants on the matched training-season splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json
from whole_game.models import set_attention as learned
from whole_game.models import set_attention_experiment as set_api

from .run import ARMS, DATA, OUTPUT, SEEDS, verify_data


POOLING = OUTPUT / "pooling"
MODELS = ("set_attention", "fixed_minutes", "cross_minutes")
SHARED_VARIANTS = {"fixed_minutes": "set_fixed_minutes", "cross_minutes": "cross_minutes"}
FIT_ARTIFACTS = ("config.json", "metrics.json", "history.json", "best.pt",
                 "train_predictions.npz", "dev_predictions.npz", "invariance_checks.json")


def fit_learned(data, folder, seed):
    folder.mkdir()
    runtime = shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
    runtime["data_loading"] = "Prepared roster and minute arrays; per-batch float32 CPU tensors"
    splits = {name: shared.load_split(data, name) for name in ("train", "dev")}
    shared.disjoint(splits)
    model = learned.SetAttentionModel(feature_count=507, **set_api.MODEL)
    model.initialize_offsets(splits["train"].score)
    parameters = sum(p.numel() for p in model.parameters())
    with (folder / "training.log").open("w") as log, redirect_stdout(log):
        history = set_api.fit(model, splits["train"], splits["dev"], folder, seed=seed, settings=shared.SETTINGS)
    write_json(folder / "config.json", dict(variant="set_attention", seed=seed, settings=shared.SETTINGS,
        runtime=runtime, data_dir=str(data), model_config=model.config, parameters=parameters,
        test_used_during_training=False, smoke_test_only=False))
    write_json(folder / "history.json", history)
    write_json(folder / "invariance_checks.json", set_api.invariances(model, splits["dev"], folder / "best.pt"))
    results = {}
    for name, split in splits.items():
        logits = learned.predict(model, *set_api.arrays(split), batch_size=shared.SETTINGS["batch_size"])
        shared.save_predictions(folder, name, split, logits)
        results[name] = shared.probability_metrics(logits, split.score)
    return dict(parameters=parameters, best_epoch=min(history, key=lambda row: row["dev_log_loss"])["epoch"],
                epochs_completed=len(history) - 1, splits=results, test_used_during_training=False)


def fit(data, output, arm, seed, model):
    if output.exists():
        config = shared.read(output / "config.json")
        if (config["variant"] != model or config["seed"] != seed or config["training_seasons"] != arm
                or config["data_dir"] != str(data) or config["settings"] != shared.SETTINGS
                or any(not (output / name).is_file() for name in FIT_ARTIFACTS)):
            raise ValueError(f"Cannot resume mismatching fit: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {model}, {arm}, seed {seed}", flush=True)
    with TemporaryDirectory(prefix=".fitting-", dir=output.parent) as temp:
        staging = Path(temp) / "run"
        if model == "set_attention":
            results = fit_learned(data, staging, seed)
        else:
            results = shared.fit_one((seed, SHARED_VARIANTS[model], data, staging, False))
        config = shared.read(staging / "config.json")
        write_json(staging / "config.json", dict(config, variant=model, training_seasons=arm))
        write_json(staging / "metrics.json", dict(results, variant=model, seed=seed, directory=str(output)))
        staging.rename(output)
    print(f"Selected {model}, {arm}, seed {seed}: dev log loss {results['splits']['dev']['log_loss']:.5f}", flush=True)
    return output


def evaluate(data_root, output):
    shared.check_frozen(output)
    for seed in SEEDS:
        shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
        test = shared.load_split(data_root / ARMS[0] / f"seed_{seed}", "test")
        for arm in ARMS:
            for model in MODELS:
                folder = output / arm / f"seed_{seed}" / model
                checkpoint = folder / "best.pt"
                if model == "set_attention":
                    scores = learned.predict(learned.load_model(checkpoint), *set_api.arrays(test),
                                             batch_size=shared.SETTINGS["batch_size"])
                else:
                    variant = SHARED_VARIANTS[model]
                    scores = shared.predict(shared.restore(variant, checkpoint), test, variant,
                                            batch_size=shared.SETTINGS["batch_size"])
                metrics = shared.probability_metrics(scores, test.score)
                shared.save_predictions(folder, "test", test, scores)
                write_json(folder / "test_metrics.json", metrics)
                print(f"Test {model}, {arm}, seed {seed}: accuracy {metrics['accuracy']:.2%}, "
                      f"log loss {metrics['log_loss']:.5f}", flush=True)
    shared.check_frozen(output)


def run(data_dir=DATA, reference_dir=OUTPUT, output_dir=POOLING, workers=3):
    data, reference, output = (Path(path).resolve() for path in (data_dir, reference_dir, output_dir))
    protected = (data, reference / "baselines", *(reference / arm for arm in ARMS))
    if (reference.is_relative_to(output)
            or any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected)):
        raise ValueError("Keep the pooling outputs separate from the data and completed fits")
    counts, inputs = verify_data(data)
    original = shared.read(reference / "experiment_manifest.json")
    if counts != original["counts"] or inputs != original["input_sha256"] or shared.SETTINGS != original["settings"]:
        raise ValueError("Require the exact Section 2.3 prepared data and training settings")
    shared.check_frozen(reference)
    shared.check_frozen(reference / "baselines")
    sources = {str(path): file_hash(path) for path in
               (Path(__file__), Path(shared.__file__), *(shared.REPOSITORY_ROOT / name for name in shared.OLD_SOURCES))}
    manifest = dict(models=list(MODELS), seeds=list(SEEDS), counts=counts, settings=shared.SETTINGS,
                    input_sha256=inputs, source_sha256=sources, reference_dir=str(reference))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "experiment_manifest.json"
    if marker.exists() and shared.read(marker) != manifest:
        raise ValueError("Resume settings, source or data changed")
    write_json(marker, manifest)

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit, data / arm / f"seed_{seed}", output / arm / f"seed_{seed}" / model, arm, seed, model)
                 for arm in ARMS for seed in SEEDS for model in MODELS]
        fits = [task.result() for task in as_completed(tasks)]
    for name, expected in (inputs | sources).items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"Input or source changed during training: {name}")

    frozen = output / "frozen_models.json"
    if not frozen.exists():
        files = {str(folder / name): file_hash(folder / name) for folder in sorted(fits) for name in FIT_ARTIFACTS}
        write_json(frozen, dict(runs=len(fits), files_sha256=files))
    evaluate(data, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--reference-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=POOLING)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
