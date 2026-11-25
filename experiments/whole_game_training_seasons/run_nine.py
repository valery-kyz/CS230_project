"""Compare new nine-season fits with the frozen six-season TA-report fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from model.common import file_hash, write_json
from . import historical, ridge_residual, run as reference
from .pooling_report import check_alignment, load_predictions
from .prepare_nine import EXPERIMENT, PROTECTED, verify_reference
from .report import clustered_intervals
from .ridge_overlap_report import score_predictions
from .ridge_residual_report import MODELS, ridge_logits, score_metrics


ARM = "all_nine"
SHARED = reference.shared


def archived_fits(seed):
    name = Path("all_six") / f"seed_{seed}"
    return {
        "ridge": reference.OUTPUT / "baselines" / name / f"ridge_seed{seed}",
        "cross_coplay": reference.OUTPUT / name,
        "ridge_residual": reference.OUTPUT / "ridge_residual" / name,
    }


def fit_seed(data, output, seed, arm=ARM):
    output.mkdir(parents=True, exist_ok=True)
    ridge = output / "ridge"
    if not ridge.exists():
        with TemporaryDirectory(prefix=".ridge-", dir=output) as temporary:
            staging = Path(temporary) / "fit"
            historical.fit_ridge_baseline(data, staging)
            config = SHARED.read(staging / "config.json")
            write_json(staging / "config.json", dict(config, seed=seed, training_seasons=arm))
            staging.rename(ridge)
    config = SHARED.read(ridge / "config.json")
    if config["data_dir"] != str(data) or config["seed"] != seed or config["training_seasons"] != arm:
        raise ValueError(f"Ridge artifacts do not match this training arm: {ridge}")
    reference.fit(data, output / "cross_coplay", arm, seed)
    ridge_residual.fit(data, ridge, output / "ridge_residual", arm, seed)
    return seed


def evaluate_seed(data, output, seed):
    SHARED.configure_runtime("cpu", seed, SHARED.SETTINGS["threads"])
    test = SHARED.load_split(data, "test")
    ridge, attention, hybrid = (output / model for model in MODELS)
    with np.load(ridge / "best.npz", allow_pickle=False) as fitted:
        margins = SHARED.margin_api.roster_difference(test) @ fitted["coefficient"] + fitted["intercept"]
        ridge_metrics = SHARED.baseline_metrics("ridge", margins, test.score, float(fitted["train_mean"]))
    SHARED.save_predictions(ridge, "test", test, margins, margins=True)
    write_json(ridge / "test_metrics.json", ridge_metrics)

    standalone = SHARED.restore("cross_coplay", attention / "best.pt")
    logits = ridge_residual.attention_scores(standalone, test)
    SHARED.save_predictions(attention, "test", test, logits)
    write_json(attention / "test_metrics.json", SHARED.probability_metrics(logits, test.score))

    with np.load(hybrid / "ridge_offset.npz", allow_pickle=False) as fitted:
        margins = ridge_residual.frozen_ridge(ridge, test, "test", fitted["coefficient"], fitted["intercept"])
        base = fitted["logit_scale"] * margins
    hybrid_model = SHARED.restore("cross_coplay", hybrid / "best.pt")
    correction = ridge_residual.attention_scores(hybrid_model, test)
    write_json(hybrid / "test_metrics.json", ridge_residual.save_predictions(hybrid, "test", test, base, correction))


def compare(data, output, summary, *, six_output=None):
    results = {arm: {model: [] for model in MODELS} for arm in ("six", "nine")}
    per_seed = {}
    test_games = []
    for seed in reference.SEEDS:
        legacy = archived_fits(seed)
        six = legacy if six_output is None else {model: six_output / f"seed_{seed}" / model for model in MODELS}
        added = {model: output / f"seed_{seed}" / model for model in MODELS}
        expected = {split: load_predictions(legacy["cross_coplay"], split, "logits")[0] for split in ("dev", "test")}
        dev_margin, test_margin = (expected[split][2] for split in ("dev", "test"))
        test_games.append(expected["test"][0])
        per_seed[str(seed)] = {}
        for arm, folders in (("six", six), ("nine", added)):
            per_seed[str(seed)][arm] = {}
            for model, folder in folders.items():
                score_field = "margin" if model == "ridge" else "logits"
                scores = []
                for split in ("dev", "test"):
                    context, values = load_predictions(folder, split, score_field)
                    check_alignment(expected[split], context, f"{folder}/{split}")
                    scores.append(values)
                scale, outcomes = score_predictions(scores[0], dev_margin, scores[1], test_margin)
                logits = ridge_logits(folders["ridge_residual"], scores[1]) if model == "ridge" else scores[1]
                losses = np.logaddexp(0., logits) - (test_margin > 0) * logits
                per_game = np.column_stack([outcomes, losses])
                results[arm][model].append(per_game)
                per_seed[str(seed)][arm][model] = {**score_metrics(per_game), "margin_scale": scale}

    ids = np.concatenate(test_games)
    pooled = {arm: {model: np.concatenate(rows) for model, rows in findings.items()}
              for arm, findings in results.items()}
    estimates = {}
    for model in MODELS:
        first, second = (pooled[arm][model] for arm in ("six", "nine"))
        changes = second - first
        estimates[model] = {"six": score_metrics(first), "nine": score_metrics(second),
                            "delta": score_metrics(changes), "paired": clustered_intervals(ids, changes[:, [0, 3]])}
    model_source = ({"archived_models": str(reference.OUTPUT)} if six_output is None
                    else {"six_season_models": str(six_output)})
    return {"split": "shuffled", "seeds": list(reference.SEEDS), "counts": summary["counts"],
            "test_predictions": len(ids), "unique_test_games": len(np.unique(ids)),
            "profile_policy": summary["profile_policy"], "prepared_data": str(data),
            **model_source, "per_seed": per_seed, "models": estimates}


def fit_freeze_evaluate(jobs, output, workers):
    """Select every checkpoint on validation before evaluating any test games."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        tasks = {pool.submit(fit_seed, *job): job[3] for job in jobs}
        for task in as_completed(tasks):
            print(f"{tasks[task]}, seed {task.result()} training complete", flush=True)

    seal = output / "frozen_models.json"
    if not seal.exists():
        checkpoints = [path for _, folder, _, _ in jobs for model in MODELS
                       for path in (folder / model).iterdir()
                       if path.name not in ("training.log", "test_predictions.npz", "test_metrics.json")]
        write_json(seal, {"files_sha256": {str(path): file_hash(path) for path in checkpoints}})
    SHARED.check_frozen(output)
    for data, folder, seed, _ in jobs:
        evaluate_seed(data, folder, seed)
    SHARED.check_frozen(output)


def run(root=EXPERIMENT, workers=3):
    verify_reference()
    root = Path(root).resolve()
    data, output = root / "data", root / "runs"
    summary = SHARED.read(data / "summary.json")
    protected = {}
    for seed in reference.SEEDS:
        original = reference.DATA / "all_six" / f"seed_{seed}"
        expanded = data / f"seed_{seed}"
        for file in PROTECTED:
            if file_hash(original / file) != file_hash(expanded / file):
                raise ValueError(f"Held-out data or transform differs for seed {seed}: {file}")
        for folder in archived_fits(seed).values():
            for split in ("dev", "test"):
                path = folder / f"{split}_predictions.npz"
                protected[str(path)] = file_hash(path)
        for path in expanded.iterdir():
            protected[str(path)] = file_hash(path)
    output.mkdir(parents=True, exist_ok=True)
    plan = {"seeds": list(reference.SEEDS), "settings": SHARED.SETTINGS, "verified_sha256": protected}
    plan_file = output / "experiment_manifest.json"
    if plan_file.exists() and SHARED.read(plan_file) != plan:
        raise ValueError("Prepared or archived experiment inputs changed")
    write_json(plan_file, plan)

    jobs = [(data / f"seed_{seed}", output / f"seed_{seed}", seed, ARM) for seed in reference.SEEDS]
    fit_freeze_evaluate(jobs, output, workers)
    if any(file_hash(Path(path)) != digest for path, digest in protected.items()):
        raise ValueError("An archived result or prepared input changed during the experiment")
    result = compare(data, output, summary)
    write_json(root / "comparison.json", result)
    for model, row in result["models"].items():
        print(f"{MODELS[model]}: {row['six']['accuracy']:.2%} to {row['nine']['accuracy']:.2%}; "
              f"log loss {row['six']['log_loss']:.4f} to {row['nine']['log_loss']:.4f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EXPERIMENT)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
