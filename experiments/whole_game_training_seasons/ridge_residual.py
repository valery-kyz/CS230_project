"""Train actual-overlap attention to correct a frozen ridge win score."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference

from .run import ARMS, DATA, OUTPUT, SEEDS, verify_data


RESIDUAL = OUTPUT / "ridge_residual"
VARIANT = "ridge_residual"
BACKBONE = "cross_coplay"
FOLDS = 5
RIDGE_PENALTY = 0.1
FIT_FILES = ("config.json", "metrics.json", "history.json", "invariance_checks.json",
             "best.pt", "ridge_offset.npz", "train_predictions.npz", "dev_predictions.npz")


def crossfit_ridge(design, target, seed):
    order = np.random.default_rng(seed).permutation(len(target))
    fold_ids = np.empty(len(target), dtype=int)
    scores = np.empty(len(target), dtype=float)
    for fold, validation in enumerate(np.array_split(order, FOLDS)):
        train = np.setdiff1d(order, validation)
        coef, bias = fit_ridge(design[train], target[train], np.ones(len(train)),
                               RIDGE_PENALTY, intercept=True)
        scores[validation] = design[validation] @ coef + bias
        fold_ids[validation] = fold
    return scores, fold_ids


def win_scale(margin, winner):
    """Fit a single positive slope for binary log loss, keeping the sign."""
    def derivative(scale):
        prob = np.exp(-np.logaddexp(0.0, -scale * margin))
        return np.mean(margin * (prob - winner))

    lower, upper = 0.0, 100.0 / np.std(margin)
    if derivative(lower) >= 0 or derivative(upper) <= 0:
        raise ValueError("Expected a finite positive ridge win-score scale")
    for _ in range(60):
        middle = (lower + upper) / 2
        if derivative(middle) > 0:
            upper = middle
        else:
            lower = middle
    return (lower + upper) / 2


def frozen_ridge(reference, data, split, coef, bias):
    margins = roster_difference(data) @ coef + bias
    with np.load(reference / f"{split}_predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["game_ids"], data.audit.game_id.astype(str).to_numpy(dtype=str))
        np.testing.assert_array_equal(saved["source_indices"], data.source_indices)
        np.testing.assert_array_equal(saved["target_margin"], data.score)
        np.testing.assert_allclose(saved["margin"], margins, atol=1e-9, rtol=1e-10)
    return margins


def attention_scores(model, data):
    return shared.predict(model, data, BACKBONE, batch_size=shared.SETTINGS["batch_size"])


def fit_attention(model, splits, base, output, seed):
    settings = shared.SETTINGS
    batch_size = settings["batch_size"]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    train = splits["train"]
    inputs = [torch.from_numpy(value) for value in shared.win_api.inputs(train, "attention")]
    target = torch.from_numpy((train.score > 0).astype(np.float32))
    offset = torch.from_numpy(base["train"].astype(np.float32))
    best = patience_best = np.inf
    stale = 0
    history = []
    for epoch in range(settings["epochs"] + 1):
        if epoch:
            model.train()
            for rows in torch.randperm(len(train), generator=generator).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                correction, _ = model(*(value[rows] for value in inputs))
                loss = F.binary_cross_entropy_with_logits(offset[rows] + correction, target[rows])
                loss.backward()
                optimizer.step()
        record = dict(epoch=epoch)
        for split, data in splits.items():
            correction = attention_scores(model, data)
            if epoch == 0:
                np.testing.assert_array_equal(correction, np.zeros(len(data), dtype=correction.dtype))
            score = base[split] + correction
            winner = data.score > 0
            record[f"{split}_log_loss"] = float(np.mean(np.logaddexp(0.0, score) - winner * score))
            record[f"{split}_accuracy"] = float(np.mean((score > 0) == winner))
        history.append(record)
        loss = record["dev_log_loss"]
        print(f"Epoch {epoch:03d} train log loss {record['train_log_loss']:.6f}, dev log loss {loss:.6f}", flush=True)
        if loss < best:
            best = loss
            torch.save(dict(config=model.config, state_dict=model.state_dict(),
                            epoch=epoch, checkpoint_metric="dev_log_loss"), output / "best.pt")
        if loss < patience_best - settings["min_delta"]:
            patience_best, stale = loss, 0
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    return history


def save_predictions(folder, split, data, base, correction):
    scores = base + correction
    np.savez(folder / f"{split}_predictions.npz", logits=scores, ridge_base_logit=base,
        correction_logit=correction, target_margin=data.score, source_indices=data.source_indices,
        game_ids=data.audit.game_id.astype(str).to_numpy(dtype=str))
    return shared.probability_metrics(scores, data.score)


def fit(data_dir, reference, folder, arm, seed):
    if folder.exists():
        config = shared.read(folder / "config.json")
        if (config["variant"] != VARIANT or config["training_seasons"] != arm or config["seed"] != seed
                or config["data_dir"] != str(data_dir) or any(not (folder / name).is_file() for name in FIT_FILES)):
            raise ValueError(f"Cannot resume mismatching fit: {folder}")
        return folder
    print(f"Training ridge correction, {arm}, seed {seed}", flush=True)
    runtime = shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
    splits = {name: shared.load_split(data_dir, name) for name in ("train", "dev")}
    shared.disjoint(splits)
    train = splits["train"]
    with np.load(reference / "best.npz", allow_pickle=False) as ridge:
        coef, bias = ridge["coefficient"], ridge["intercept"]
    frozen_ridge(reference, train, "train", coef, bias)
    out_of_fold, fold_ids = crossfit_ridge(roster_difference(train), train.score, seed)
    scale = win_scale(out_of_fold, train.score > 0)
    base = {"train": scale * out_of_fold,
            "dev": scale * frozen_ridge(reference, splits["dev"], "dev", coef, bias)}
    model = shared.new_model(BACKBONE, train.score)
    with torch.no_grad():
        model.backbone.scorer[-1].weight.zero_()
        model.backbone.scorer[-1].bias.zero_()
        model.backbone.home_bias.zero_()

    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fitting-", dir=folder.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        with (stage / "training.log").open("w") as stream, redirect_stdout(stream):
            history = fit_attention(model, splits, base, stage, seed)
        model = shared.restore(BACKBONE, stage / "best.pt")
        np.savez(stage / "ridge_offset.npz", coefficient=coef, intercept=bias, logit_scale=scale,
                 fold_ids=fold_ids)
        write_json(stage / "config.json", dict(variant=VARIANT, seed=seed, training_seasons=arm,
            data_dir=str(data_dir), settings=shared.SETTINGS, runtime=runtime, model_config=model.config,
            ridge_folds=FOLDS, ridge_checkpoint=str(reference / "best.npz"), ridge_logit_scale=scale,
            attention_parameters=sum(p.numel() for p in model.parameters()), test_used_during_training=False))
        write_json(stage / "history.json", history)
        write_json(stage / "invariance_checks.json", shared.win_api.invariances(
            model, splits["dev"], "attention", stage / "best.pt"))
        metrics = {name: save_predictions(stage, name, data, base[name], attention_scores(model, data))
                   for name, data in splits.items()}
        write_json(stage / "metrics.json", dict(splits=metrics, test_used_during_training=False,
            best_epoch=min(history, key=lambda row: row["dev_log_loss"])["epoch"]))
        stage.rename(folder)
    print(f"Selected {arm}, seed {seed}: dev log loss {metrics['dev']['log_loss']:.5f}", flush=True)
    return folder


def evaluate(data, reference, output):
    shared.check_frozen(output)
    for seed in SEEDS:
        shared.configure_runtime("cpu", seed, shared.SETTINGS["threads"])
        test = shared.load_split(data / ARMS[0] / f"seed_{seed}", "test")
        for arm in ARMS:
            name = Path(arm) / f"seed_{seed}"
            folder = output / name
            ridge = reference / "baselines" / name / f"ridge_seed{seed}"
            with np.load(folder / "ridge_offset.npz", allow_pickle=False) as base:
                margin = frozen_ridge(ridge, test, "test", base["coefficient"], base["intercept"])
                score = base["logit_scale"] * margin
            correction = attention_scores(shared.restore(BACKBONE, folder / "best.pt"), test)
            metrics = save_predictions(folder, "test", test, score, correction)
            write_json(folder / "test_metrics.json", metrics)
            print(f"Test {arm}, seed {seed}: {metrics['accuracy']:.2%}, log loss {metrics['log_loss']:.5f}", flush=True)
    shared.check_frozen(output)


def run(data_dir=DATA, reference_dir=OUTPUT, output_dir=RESIDUAL, workers=3):
    data, reference, output = (Path(path).resolve() for path in (data_dir, reference_dir, output_dir))
    protected = (data, reference / "baselines", *(reference / arm for arm in ARMS))
    if (reference.is_relative_to(output)
            or any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected)):
        raise ValueError("Keep new outputs separate from prepared data and reference fits")
    counts, hashes = verify_data(data)
    original = shared.read(reference / "experiment_manifest.json")
    if counts != original["counts"] or hashes != original["input_sha256"] or shared.SETTINGS != original["settings"]:
        raise ValueError("Require the exact matched data and reference settings")
    shared.check_frozen(reference)
    shared.check_frozen(reference / "baselines")
    sources = (Path(__file__), Path(shared.__file__), *(shared.REPOSITORY_ROOT / n for n in shared.OLD_SOURCES))
    hashes.update({str(path): file_hash(path) for path in sources})
    manifest = dict(settings=shared.SETTINGS, counts=counts, seeds=list(SEEDS), ridge_folds=FOLDS,
                    file_sha256=hashes, reference_dir=str(reference))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "experiment_manifest.json"
    if marker.exists() and shared.read(marker) != manifest:
        raise ValueError("Resume requires the same inputs, sources, and settings")
    write_json(marker, manifest)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = []
        for arm in ARMS:
            for seed in SEEDS:
                name = Path(arm) / f"seed_{seed}"
                ridge = reference / "baselines" / name / f"ridge_seed{seed}"
                tasks.append(pool.submit(fit, data / name, ridge, output / name, arm, seed))
        fits = [task.result() for task in as_completed(tasks)]
    for path, expected in hashes.items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Data or source changed during training: {path}")
    frozen = output / "frozen_models.json"
    if not frozen.exists():
        file_hashes = {str(folder / name): file_hash(folder / name) for folder in sorted(fits) for name in FIT_FILES}
        write_json(frozen, dict(runs=len(fits), files_sha256=file_hashes))
    evaluate(data, reference, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--reference-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=RESIDUAL)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
