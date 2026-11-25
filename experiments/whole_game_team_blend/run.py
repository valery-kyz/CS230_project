"""Compare gated and appended team context in standalone co-play attention."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.whole_game_identity_ablation import run as identity
from experiments.whole_game_identity_ablation.data import IdentityVocab
from experiments.whole_game_identity_ablation.report import write_report
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_standalone_identity import run as standalone
from model.common import file_hash, write_json

from .model import TeamBlend


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / "whole_game_standalone_identity" / "outputs" / "matched"
VARIANTS = ("team_gate_4d", "team_gate_32d", "team_append_32d")


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TeamBlend(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def fit_variant(protocol, arm, seed, train, dev, vocabulary, settings, output):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    config = dict(architecture="attention", model_config=shared.VARIANTS["cross_coplay"]["model"],
                  objective="bce", margin_scale=float(np.std(train.margin, dtype=float)))
    players, franchises, seasons = vocabulary.sizes
    winner = torch.from_numpy((train.margin > 0).astype(np.float32))
    model = TeamBlend(config, arm, num_players=players - 1, num_franchises=franchises - 1,
                      num_team_seasons=seasons - 1, train_home_win_rate=float(np.mean(train.margin > 0)))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    log_loss = identity.log_loss
    predict = standalone.predict
    best_scores = predict(model, dev, settings)
    best = significant = log_loss(best_scores, dev.margin)
    best_epoch = stale = 0
    best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=log_loss(predict(model, train, settings), train.margin),
                    dev_log_loss=best)]
    started = monotonic()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        cumulative_loss = 0.
        for rows in torch.randperm(len(winner), generator=order).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(value[rows] for value in train.features), *(value[rows] for value in train.identities))
            loss = F.binary_cross_entropy_with_logits(logits, winner[rows])
            (loss + model.regularization()).backward()
            optimizer.step()
            cumulative_loss += loss.item() * len(rows)
        dev_scores = predict(model, dev, settings)
        dev_loss = log_loss(dev_scores, dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=cumulative_loss / len(winner), dev_log_loss=dev_loss))
        if dev_loss < best:
            best, best_epoch, best_scores = dev_loss, epoch, dev_scores
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        if dev_loss < significant - settings.min_delta:
            significant, stale = dev_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= settings.patience:
            print(f"{protocol} seed {seed} {arm} epoch {epoch:02d} dev {dev_loss:.5f}, "
                  f"best {best:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= settings.patience:
            break

    model.load_state_dict(best_state)
    masked = predict(model, dev, settings, mask_identity=True)
    probability = torch.from_numpy(best_scores).sigmoid()
    masked_probability = torch.from_numpy(masked).sigmoid()
    diagnostics = {
        "dev_masked_delta_log_loss": log_loss(masked, dev.margin) - best,
        "dev_masked_mean_abs_probability_change": float((probability - masked_probability).abs().mean()),
    }
    report = dict(best_epoch=best_epoch, history=history, diagnostics=diagnostics,
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  swap_max_abs_logit_error=identity.check_swap(model, dev),
                  roster_reordering_max_abs_logit_error=standalone.check_roster_order(model, dev))
    torch.save(dict(config=model.config, state_dict=best_state, epoch=best_epoch), output / f"{arm}.pt")
    write_json(output / f"{arm}_fit.json", report)
    return report


def save_predictions(folder, reference, name, data, settings):
    path = reference / f"{name}_predictions.npz"
    with np.load(path, allow_pickle=False) as saved:
        for key, actual in (("game_ids", data.game_ids), ("target_margin", data.margin),
                            ("source_indices", data.source_indices)):
            np.testing.assert_array_equal(saved[key], actual, err_msg=f"{key} differ at {path}")
        baseline = saved["baseline"].astype(float)
    replay = standalone.predict(load_model(reference / "baseline.pt"), data, settings)
    np.testing.assert_allclose(baseline, replay, atol=2e-6, rtol=2e-6)
    values = {arm: standalone.predict(load_model(folder / f"{arm}.pt"), data, settings) for arm in VARIANTS}
    np.savez_compressed(folder / f"{name}_predictions.npz", game_ids=data.game_ids,
                        source_indices=data.source_indices, target_margin=data.margin,
                        baseline=baseline, **values)


def fit_seed(protocol, seed, settings, output):
    shared.configure_runtime("cpu", seed, settings.threads)
    data_dir = standalone.data_directory(protocol, seed)
    reference = REFERENCE / protocol / f"seed_{seed}"
    old = shared.read(reference / "fit.json")
    train, dev = (shared.load_split(data_dir, name) for name in ("train", "dev"))
    shared.disjoint(dict(train=train, dev=dev))
    train, vocabulary = standalone.split_with_identities(data_dir, "train", train)
    dev, _ = standalone.split_with_identities(data_dir, "dev", dev, vocabulary)
    if vocabulary.to_dict() != shared.read(reference / "vocabulary.json"):
        raise ValueError("Training vocabulary differs from the matched standalone run")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "vocabulary.json", vocabulary.to_dict())
    variants = {"baseline": old["variants"]["baseline"]}
    for arm in VARIANTS:
        metadata = output / f"{arm}_fit.json"
        if (output / f"{arm}.pt").is_file() and metadata.is_file():
            variants[arm] = shared.read(metadata)
        else:
            variants[arm] = fit_variant(protocol, arm, seed, train, dev, vocabulary, settings, output)
    save_predictions(output, reference, "dev", dev, settings)
    write_json(output / "fit.json", dict(protocol=protocol, seed=seed, variants=variants,
               baseline_checkpoint=str(reference / "baseline.pt"), counts=old["counts"],
               coverage={"train": train.coverage, "dev": dev.coverage}, test_used_during_training=False))


def evaluate_seed(protocol, seed, settings, output):
    data_dir = standalone.data_directory(protocol, seed)
    reference = REFERENCE / protocol / f"seed_{seed}"
    vocabulary = IdentityVocab.from_dict(shared.read(output / "vocabulary.json"))
    test = shared.load_split(data_dir, "test")
    for name in ("train", "dev"):
        game_ids = pd.read_parquet(data_dir / f"{name}_audit.parquet", columns=["game_id"]).game_id
        if set(test.audit.game_id).intersection(game_ids):
            raise ValueError("Test games overlap with training or validation")
    test, _ = standalone.split_with_identities(data_dir, "test", test, vocabulary)
    save_predictions(output, reference, "test", test, settings)
    write_json(output / "test_coverage.json", test.coverage)


def run(output, workers):
    reference_manifest = REFERENCE / "experiment.json"
    reference = shared.read(reference_manifest)
    shared.check_frozen(REFERENCE)
    protocols, seeds = tuple(reference["protocols"]), tuple(reference["seeds"])
    settings = identity.Settings(**reference["settings"])
    specification = dict(protocols=list(protocols), seeds=list(seeds), variants=["baseline", *VARIANTS],
                         settings=reference["settings"], baseline=str(REFERENCE),
                         sha256={str(path): file_hash(path) for path in (
                             Path(__file__), ROOT / "model.py", reference_manifest,
                             REFERENCE / "frozen_models.json")})
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires the same source and standalone reference")
    write_json(manifest, specification)
    jobs = [(protocol, seed, output / protocol / f"seed_{seed}") for protocol in protocols for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, protocol, seed, settings, folder)
                 for protocol, seed, folder in jobs]
        for task in tasks:
            task.result()

    freeze = output / "frozen_models.json"
    if not freeze.exists():
        files = ("fit.json", "vocabulary.json", "dev_predictions.npz", *(f"{arm}.pt" for arm in VARIANTS))
        write_json(freeze, dict(files_sha256={str(folder / name): file_hash(folder / name)
                                             for _, _, folder in jobs for name in files}))
    shared.check_frozen(output)
    shared.check_frozen(REFERENCE)
    torch.set_num_threads(settings.threads)
    for protocol, seed, folder in jobs:
        evaluate_seed(protocol, seed, settings, folder)
    shared.check_frozen(output)
    for protocol in protocols:
        write_report(output / protocol, seeds, ("baseline", *VARIANTS), include_ridge=False)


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
