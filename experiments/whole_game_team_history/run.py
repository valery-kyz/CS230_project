"""Evaluate explicit team histories in a chronological pregame backtest."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.whole_game_identity_ablation import run as identity
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons.ridge_residual import RIDGE_PENALTY, win_scale
from model.common import file_hash, write_json
from model.diagnose import fit_ridge
from whole_game.models.train import roster_difference

from . import data as dataset
from .model import PregameAttention, VARIANTS
from .report import write_report


SEEDS = (42, 43, 44)
SETTINGS = dict(epochs=80, patience=14, min_delta=0.0001, batch_size=128,
                learning_rate=0.001, threads=2, ridge_warmup_games=512, ridge_fold_count=8)
FEATURES = (*shared.CORE, *shared.GRAPHS, "history", "history_mask")


def load(directory, split):
    with np.load(directory / f"{split}.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in (*FEATURES, "margin", "game_ids", "source_indices", "game_dates")}
    if (np.unique(arrays["game_ids"]).size != len(arrays["game_ids"])
            or np.any(arrays["margin"] == 0) or np.any(np.diff(arrays["game_dates"]) < np.timedelta64(0, "D"))):
        raise ValueError("Invalid pregame partition")
    return SimpleNamespace(**arrays)


def as_partition(data, offset, select=slice(None)):
    return SimpleNamespace(features=tuple(torch.from_numpy(getattr(data, key)[select]) for key in FEATURES),
                           offset=offset[select], margin=data.margin[select], game_ids=data.game_ids[select],
                           source_indices=data.source_indices[select])


def fit_linear(design, margins):
    return fit_ridge(design, margins, np.ones(len(margins)), RIDGE_PENALTY, intercept=True)


def train_ridge(data, output):
    design = roster_difference(data)
    dates = np.unique(data.game_dates)
    warmup_date = data.game_dates[SETTINGS["ridge_warmup_games"] - 1]
    # Every training offset is predicted by a model fit strictly before its date block.
    blocks = np.array_split(dates[dates > warmup_date], SETTINGS["ridge_fold_count"])
    offset = np.full(len(design), np.nan)
    folds = []
    for block in blocks:
        if not len(block):
            raise ValueError("Too few dates for forward-chaining training offsets")
        prior = data.game_dates < block[0]
        rows = (data.game_dates >= block[0]) & (data.game_dates <= block[-1])
        coef, intercept = fit_linear(design[prior], data.margin[prior])
        offset[rows] = design[rows] @ coef + intercept
        folds.append(dict(train_through=str(data.game_dates[prior][-1]), predict_from=str(block[0]),
                          predict_through=str(block[-1]), train_games=int(prior.sum()),
                          predict_games=int(rows.sum())))
    usable = np.isfinite(offset)
    scale = win_scale(offset[usable], data.margin[usable] > 0)
    coef, intercept = fit_linear(design, data.margin)
    np.savez(output / "ridge.npz", coefficient=coef, intercept=intercept, scale=scale,
             train_offset=scale * offset, train_ids=data.game_ids)
    write_json(output / "ridge_folds.json", folds)
    return int(usable.sum())


def get_partitions(data_dir, output):
    train, dev = (load(data_dir, name) for name in ("train", "dev"))
    if train.game_dates.max() >= dev.game_dates.min() or set(train.game_ids) & set(dev.game_ids):
        raise ValueError("Training must precede validation")
    with np.load(output / "ridge.npz", allow_pickle=False) as offset:
        np.testing.assert_array_equal(train.game_ids, offset["train_ids"])
        train_logits = offset["train_offset"]
        dev_logits = offset["scale"] * (roster_difference(dev) @ offset["coefficient"] + offset["intercept"])
    return as_partition(train, train_logits, np.isfinite(train_logits)), as_partition(dev, dev_logits)


@torch.inference_mode()
def predict(model, partition, *, history="observed"):
    model.eval()
    corrections = []
    for start in range(0, len(partition.margin), SETTINGS["batch_size"]):
        rows = slice(start, start + SETTINGS["batch_size"])
        lineup = [value[rows] for value in partition.features[:7]]
        context, active = (value[rows] for value in partition.features[7:])
        if history == "masked":
            active = torch.zeros_like(active)
        elif history == "reversed":
            positions = torch.arange(context.size(2))
            index = (active.sum(dim=-1, keepdim=True) - 1 - positions).clamp_min(0)
            context = context.gather(2, index[..., None].expand_as(context))
        corrections.append(model(*lineup, context, active))
    prediction = partition.offset + torch.cat(corrections).numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite win score")
    return prediction


@torch.inference_mode()
def check_swap(model, partition):
    model.eval()
    home, away, hw, aw, hh, aa, ha, context, active = (feature[:16] for feature in partition.features)
    actual = model(home, away, hw, aw, hh, aa, ha, context, active)
    reversed_score = model(away, home, aw, hw, aa, hh, ha.transpose(1, 2), context.flip((1,)),
                           active.flip((1,)), venue_sign=-1.)
    torch.testing.assert_close(actual, -reversed_score, atol=3e-6, rtol=3e-6)


def fit_arm(variant, seed, train, dev, output):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = PregameAttention(variant, train.features[0].shape[-1], train.features[-2].shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"])
    offsets = torch.from_numpy(train.offset.astype(np.float32))
    winner = torch.from_numpy((train.margin > 0).astype(np.float32))
    loss_fn = identity.log_loss
    np.testing.assert_array_equal(predict(model, dev), dev.offset)
    best = significant = loss_fn(dev.offset, dev.margin)
    best_epoch = stale = 0
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=loss_fn(train.offset, train.margin), dev_log_loss=best)]
    started = monotonic()
    for epoch in range(1, SETTINGS["epochs"] + 1):
        model.train()
        total = 0.
        for rows in torch.randperm(len(winner), generator=order).split(SETTINGS["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            score = offsets[rows] + model(*(value[rows] for value in train.features))
            loss = F.binary_cross_entropy_with_logits(score, winner[rows])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        dev_loss = loss_fn(predict(model, dev), dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total / len(winner), dev_log_loss=dev_loss))
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if dev_loss < significant - SETTINGS["min_delta"]:
            significant, stale = dev_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= SETTINGS["patience"]:
            print(f"Seed {seed} {variant} epoch {epoch:02d} dev {dev_loss:.5f}, "
                  f"best {best:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= SETTINGS["patience"]:
            break
    model.load_state_dict(state)
    check_swap(model, dev)
    diagnostics = {}
    if variant != "baseline":
        diagnostics["dev_log_loss_change_with_history_masked"] = loss_fn(
            predict(model, dev, history="masked"), dev.margin) - best
    if variant == "gru_history":
        diagnostics["dev_log_loss_change_with_history_reversed"] = loss_fn(
            predict(model, dev, history="reversed"), dev.margin) - best
    result = dict(best_epoch=best_epoch, history=history, diagnostics=diagnostics,
                  parameter_count=sum(value.numel() for value in model.parameters()))
    torch.save(dict(config=model.config, state_dict=state, epoch=best_epoch), output / f"{variant}.pt")
    write_json(output / f"{variant}_fit.json", result)
    return result


def save_predictions(output, method, partition):
    logits = {}
    for variant in VARIANTS:
        checkpoint = torch.load(output / f"{variant}.pt", map_location="cpu", weights_only=True)
        model = PregameAttention(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        logits[variant] = predict(model, partition)
    np.savez_compressed(output / f"{method}_predictions.npz", game_ids=partition.game_ids,
                        source_indices=partition.source_indices, target_margin=partition.margin,
                        ridge=partition.offset, **logits)


def fit_seed(data_dir, output, seed):
    shared.configure_runtime("cpu", seed, SETTINGS["threads"])
    train, dev = get_partitions(data_dir, output)
    folder = output / f"seed_{seed}"
    folder.mkdir(exist_ok=True)
    variants = {}
    for variant in VARIANTS:
        metadata = folder / f"{variant}_fit.json"
        if metadata.is_file() and (folder / f"{variant}.pt").is_file():
            variants[variant] = shared.read(metadata)
        else:
            variants[variant] = fit_arm(variant, seed, train, dev, folder)
    save_predictions(folder, "dev", dev)
    write_json(folder / "fit.json", dict(protocol="chronological", seed=seed, variants=variants,
               test_used_during_training=False))


def evaluate(data_dir, output):
    test = load(data_dir, "test")
    for name in ("train", "dev"):
        with np.load(data_dir / f"{name}.npz", allow_pickle=False) as past:
            if past["game_dates"].max() >= test.game_dates.min() or set(past["game_ids"]) & set(test.game_ids):
                raise ValueError("Test must follow earlier partitions")
    with np.load(output / "ridge.npz", allow_pickle=False) as ridge:
        offset = ridge["scale"] * (roster_difference(test) @ ridge["coefficient"] + ridge["intercept"])
    partition = as_partition(test, offset)
    for seed in SEEDS:
        save_predictions(output / f"seed_{seed}", "test", partition)
    return len(test.margin)


def run(output, workers):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    settings = dict(settings=SETTINGS, seeds=list(SEEDS),
                    sources={name: file_hash(dataset.ROOT / name) for name in (
                        "data.py", "projection.py", "history.py", "model.py", "run.py")})
    if manifest.exists() and shared.read(manifest) != settings:
        raise ValueError("Resume requires the same source files and settings")
    write_json(manifest, settings)
    data_dir = output / "data"
    info = (shared.read(data_dir / "data.json") if (data_dir / "data.json").is_file()
            else dataset.prepare(data_dir))
    torch.set_num_threads(SETTINGS["threads"])
    train_count = train_ridge(load(data_dir, "train"), output)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, data_dir, output, seed) for seed in SEEDS]
        for task in tasks:
            task.result()
    freeze = output / "frozen_models.json"
    if not freeze.exists():
        files = ("fit.json", "dev_predictions.npz", *(f"{arm}.pt" for arm in VARIANTS))
        paths = [output / f"seed_{seed}" / name for seed in SEEDS for name in files]
        paths.extend((output / "ridge.npz", output / "ridge_folds.json"))
        write_json(freeze, dict(files_sha256={str(path): file_hash(path) for path in paths}))
    shared.check_frozen(output)
    test_count = evaluate(data_dir, output)
    shared.check_frozen(output)
    info["game_counts"] = dict(train=train_count, dev=info["eligible_counts"]["dev"], test=test_count)
    write_report(output, SEEDS, info=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=dataset.ROOT / "outputs" / "chronological")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
