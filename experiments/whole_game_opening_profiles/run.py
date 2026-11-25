"""Compare pregame ridge and co-play models with fixed opening-season player profiles."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.whole_game_identity_ablation import run as identity
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons import ridge_residual as ridge
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference
from whole_game.models.win_model import WinModel, load_model

from . import data


ROOT = Path(__file__).resolve().parent
PROTOCOLS = ("chronological", "shuffled")
PARTITIONS = ("train", "dev", "test")
ARMS = ("standalone", "hybrid")
SEEDS = (42, 43, 44)
SETTINGS = identity.Settings(threads=1)


def fit_ridge_offsets(train, dev, seed, folder):
    design = roster_difference(train)
    out_of_fold, fold_ids = ridge.crossfit_ridge(design, train.margin, seed)
    scale = ridge.win_scale(out_of_fold, train.margin > 0)
    coef, intercept = fit_ridge(design, train.margin, np.ones(len(design)),
                               ridge.RIDGE_PENALTY, intercept=True)
    np.savez(folder / "ridge.npz", coefficient=coef, intercept=intercept, logit_scale=scale, fold_ids=fold_ids)
    return scale * out_of_fold, scale * (roster_difference(dev) @ coef + intercept)


def features(partition):
    return shared.win_api.inputs(partition, "attention")


def predict_attention(model, partition, offset=None):
    scores, _ = shared.win_api.infer(model, features(partition), batch_size=SETTINGS.batch_size)
    result = scores.astype(np.float64) if offset is None else offset + scores
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite pregame win scores")
    return result


def fit_arm(protocol, name, seed, train, dev, ridge_train, ridge_dev, output):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    width = train.home.shape[-1]
    if width != 508 or dev.home.shape[-1] != width:
        raise ValueError("Expected 507 lagged features plus the missing-profile flag")
    config = dict(shared.VARIANTS["cross_coplay"]["model"], feature_count=width)
    model = WinModel("attention", config, objective="bce",
                     margin_scale=float(np.std(train.margin, dtype=np.float64)))
    if name == "hybrid":
        with torch.no_grad():
            model.backbone.scorer[-1].weight.zero_()
            model.backbone.scorer[-1].bias.zero_()
        np.testing.assert_array_equal(predict_attention(model, dev, ridge_dev), ridge_dev)
    else:
        model.initialize_offsets(train.margin)
    train_offset = torch.from_numpy(ridge_train.astype(np.float32)) if name == "hybrid" else None
    dev_offset = ridge_dev if name == "hybrid" else None
    log_loss = identity.log_loss
    best = significant = log_loss(predict_attention(model, dev, dev_offset), dev.margin)
    best_epoch = stale = 0
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=log_loss(
        predict_attention(model, train, ridge_train if name == "hybrid" else None), train.margin),
        dev_log_loss=best)]
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS.learning_rate)
    tensors = tuple(torch.from_numpy(value) for value in features(train))
    winners = torch.from_numpy((train.margin > 0).astype(np.float32))
    started = monotonic()
    for epoch in range(1, SETTINGS.epochs + 1):
        model.train()
        total = 0.
        for rows in torch.randperm(len(winners), generator=order).split(SETTINGS.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(*(value[rows] for value in tensors))
            if train_offset is not None:
                logits = train_offset[rows] + logits
            loss = F.binary_cross_entropy_with_logits(logits, winners[rows])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        dev_loss = log_loss(predict_attention(model, dev, dev_offset), dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total / len(winners), dev_log_loss=dev_loss))
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if dev_loss < significant - SETTINGS.min_delta:
            significant, stale = dev_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= SETTINGS.patience:
            print(f"{protocol} seed {seed} {name} epoch {epoch:02d} dev {dev_loss:.5f}, "
                  f"best {best:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= SETTINGS.patience:
            break
    model.load_state_dict(state)
    h, a, mh, ma, hh, aa, ha = [value[:16] for value in features(dev)]
    first, _ = shared.win_api.infer(model, (h, a, mh, ma, hh, aa, ha))
    reverse, _ = shared.win_api.infer(model, (a, h, ma, mh, aa, hh, ha.transpose(0, 2, 1)), venue_sign=-1.)
    np.testing.assert_allclose(first, -reverse, atol=3e-6, rtol=3e-6)
    result = dict(best_epoch=best_epoch, history=history,
                  parameter_count=sum(value.numel() for value in model.parameters()))
    torch.save(dict(config=model.config, state_dict=state, epoch=best_epoch), output / f"{name}.pt")
    write_json(output / f"{name}_fit.json", result)
    return result


def save_predictions(folder, method, partition):
    with np.load(folder / "ridge.npz", allow_pickle=False) as ridge_fit:
        offset = ridge_fit["logit_scale"] * (
            roster_difference(partition) @ ridge_fit["coefficient"] + ridge_fit["intercept"])
    predictions = {}
    for arm in ARMS:
        model = load_model(folder / f"{arm}.pt")
        predictions[arm] = predict_attention(model, partition, offset if arm == "hybrid" else None)
    np.savez_compressed(folder / f"{method}_predictions.npz",
                        game_ids=partition.game_ids, source_indices=partition.source_indices,
                        target_margin=partition.margin, ridge=offset, **predictions)


def fit_seed(protocol, seed, inputs, output):
    shared.configure_runtime("cpu", seed, SETTINGS.threads)
    train, dev = (data.load_split(inputs, split) for split in ("train", "dev"))
    if set(train.game_ids) & set(dev.game_ids):
        raise ValueError("Training and validation contain the same game")
    if protocol == "chronological" and train.game_dates.max() >= dev.game_dates.min():
        raise ValueError("Chronological training dates must precede validation")
    output.mkdir(parents=True, exist_ok=True)
    train_scores, dev_scores = fit_ridge_offsets(train, dev, seed, output)
    variants = {}
    for arm in ARMS:
        metadata = output / f"{arm}_fit.json"
        if metadata.is_file() and (output / f"{arm}.pt").is_file():
            variants[arm] = shared.read(metadata)
        else:
            variants[arm] = fit_arm(protocol, arm, seed, train, dev, train_scores, dev_scores, output)
    save_predictions(output, "dev", dev)
    info = shared.read(inputs / "data.json")
    write_json(output / "fit.json", dict(protocol=protocol, seed=seed, variants=variants,
               counts=info["game_counts"], coverage=info.get("profile_coverage", {}),
               test_used_during_training=False))


def evaluate_seed(protocol, inputs, output):
    test = data.load_split(inputs, "test")
    for split in ("train", "dev"):
        with np.load(inputs / f"{split}.npz", allow_pickle=False) as earlier:
            if set(test.game_ids) & set(earlier["game_ids"]):
                raise ValueError("Test games overlap with an earlier partition")
            if protocol == "chronological" and earlier["game_dates"].max() >= test.game_dates.min():
                raise ValueError("Chronological test dates must follow training and validation")
    save_predictions(output, "test", test)


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    specification = dict(seeds=list(SEEDS), settings=asdict(SETTINGS), arms=["ridge", *ARMS],
                         sources={str(path): file_hash(path) for path in (Path(__file__), Path(data.__file__))})
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires identical training sources and settings")
    write_json(manifest, specification)
    jobs = []
    reports = {}
    for protocol in PROTOCOLS:
        reports[protocol] = {}
        for seed in SEEDS:
            inputs = output / "data" / protocol
            if protocol == "shuffled":
                inputs /= f"seed_{seed}"
            info = (shared.read(inputs / "data.json") if (inputs / "data.json").is_file()
                    else data.prepare(inputs, protocol, seed if protocol == "shuffled" else None))
            reports[protocol][str(seed)] = info
            jobs.append((protocol, seed, inputs, output / protocol / f"seed_{seed}"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, *job) for job in jobs]
        for task in tasks:
            task.result()

    freeze = output / "frozen_models.json"
    if not freeze.exists():
        names = ("fit.json", "dev_predictions.npz", "ridge.npz", *(f"{arm}.pt" for arm in ARMS))
        files = {str(folder / name): file_hash(folder / name) for _, _, _, folder in jobs for name in names}
        write_json(freeze, dict(files_sha256=files))
    shared.check_frozen(output)
    torch.set_num_threads(SETTINGS.threads)
    for protocol, _, inputs, folder in jobs:
        evaluate_seed(protocol, inputs, folder)
    shared.check_frozen(output)
    from .report import write_report
    for protocol in PROTOCOLS:
        write_report(output / protocol, SEEDS, info=reports[protocol])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "matched")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
