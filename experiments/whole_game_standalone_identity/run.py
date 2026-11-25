"""Test identity features in standalone whole-game co-play attention."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.whole_game_identity_ablation import run as shared_identity
from experiments.whole_game_identity_ablation.data import IdentityVocab
from experiments.whole_game_shuffled import run as shared
from model.common import file_hash, write_json

from .model import StandaloneIdentity


SEEDS = shared_identity.SEEDS
PROTOCOLS = ("chronological", "shuffled")
VARIANTS = ("baseline", "player_8d", "team_4d_pool", "team_4d_query")
OPTIONAL_VARIANTS = ("franchise", "franchise_season")


def data_directory(protocol, seed):
    return shared_identity.sources(protocol, seed)[0]


def split_with_identities(data_dir, name, data, vocabulary=None):
    # The shared input wrapper accepts an offset. Standalone models always have zero offset.
    return shared_identity.make_split(data_dir, name, data, np.zeros(len(data)), vocabulary)


def predict(model, split, settings, *, mask_identity=False):
    return shared_identity.predict(model, split, settings.batch_size, mask_identity=mask_identity)


@torch.inference_mode()
def check_roster_order(model, split):
    model.eval()
    h, a, mh, ma, hh, aa, ha = (value[:16] for value in split.features)
    ph, pa, th, ta, sh, sa = (value[:16] for value in split.identities)
    rng = torch.Generator().manual_seed(23)
    hp = torch.randperm(h.shape[1], generator=rng)
    ap = torch.randperm(a.shape[1], generator=rng)
    original = model(h, a, mh, ma, hh, aa, ha, ph, pa, th, ta, sh, sa)
    reordered = model(h[:, hp], a[:, ap], mh[:, hp], ma[:, ap], hh[:, hp][:, :, hp],
                      aa[:, ap][:, :, ap], ha[:, hp][:, :, ap], ph[:, hp], pa[:, ap], th, ta, sh, sa)
    torch.testing.assert_close(original, reordered, atol=3e-6, rtol=3e-6)
    return float((original - reordered).abs().max())


def fit_variant(protocol, variant, seed, train, dev, vocabulary, settings, output):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    config = dict(architecture="attention", model_config=shared.VARIANTS["cross_coplay"]["model"],
                  objective="bce", margin_scale=float(np.std(train.margin, dtype=float)))
    players, franchises, seasons = vocabulary.sizes
    outcomes = torch.from_numpy((train.margin > 0).astype(np.float32))
    model = StandaloneIdentity(config, variant, num_players=players - 1,
                               num_franchises=franchises - 1, num_team_seasons=seasons - 1,
                               train_home_win_rate=float(np.mean(train.margin > 0)))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    log_loss = shared_identity.log_loss
    best = significant = log_loss(predict(model, dev, settings), dev.margin)
    best_epoch = stale = 0
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=log_loss(predict(model, train, settings), train.margin),
                    dev_log_loss=best)]
    started = monotonic()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(train.margin), generator=order).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(value[batch] for value in train.features),
                           *(value[batch] for value in train.identities))
            loss = F.binary_cross_entropy_with_logits(logits, outcomes[batch])
            (loss + model.regularization()).backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        dev_loss = log_loss(predict(model, dev, settings), dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total_loss / len(train.margin), dev_log_loss=dev_loss))
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if dev_loss < significant - settings.min_delta:
            significant, stale = dev_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= settings.patience:
            print(f"{protocol} seed {seed} {variant} epoch {epoch:02d} dev {dev_loss:.5f}, "
                  f"best {best:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= settings.patience:
            break

    model.load_state_dict(best_state)
    masked = predict(model, dev, settings, mask_identity=True)
    diagnostics = {"dev_masked_delta_log_loss": log_loss(masked, dev.margin) - best}
    if variant == "player_8d":
        ratios = model.projected_identity_ratio(*dev.features[:4], *dev.identities[:2])
        diagnostics["id_scale_ratio"] = float(ratios.median())
    metadata = dict(best_epoch=best_epoch, history=history, diagnostics=diagnostics,
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    swap_max_abs_logit_error=shared_identity.check_swap(model, dev),
                    roster_reordering_max_abs_logit_error=check_roster_order(model, dev))
    torch.save(dict(config=model.config, state_dict=best_state, epoch=best_epoch), output / f"{variant}.pt")
    write_json(output / f"{variant}_fit.json", metadata)
    return metadata


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = StandaloneIdentity(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def save_predictions(output, name, data, variants, settings):
    predictions = {arm: predict(restore(output / f"{arm}.pt"), data, settings) for arm in variants}
    np.savez_compressed(output / f"{name}_predictions.npz", game_ids=data.game_ids,
                        source_indices=data.source_indices, target_margin=data.margin, **predictions)


def fit_seed(protocol, seed, variants, settings, output):
    shared.configure_runtime("cpu", seed, settings.threads)
    data_dir = data_directory(protocol, seed)
    train, dev = (shared.load_split(data_dir, name) for name in ("train", "dev"))
    shared.disjoint(dict(train=train, dev=dev))
    if protocol == "chronological" and train.audit.game_date.max() >= dev.audit.game_date.min():
        raise ValueError("Chronological training dates must precede validation dates")
    train, vocabulary = split_with_identities(data_dir, "train", train)
    dev, _ = split_with_identities(data_dir, "dev", dev, vocabulary)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "vocabulary.json", vocabulary.to_dict())
    metrics = {}
    for arm in variants:
        metadata = output / f"{arm}_fit.json"
        if (output / f"{arm}.pt").is_file() and metadata.is_file():
            metrics[arm] = shared.read(metadata)
        else:
            metrics[arm] = fit_variant(protocol, arm, seed, train, dev, vocabulary, settings, output)
    save_predictions(output, "dev", dev, variants, settings)
    write_json(output / "fit.json", dict(protocol=protocol, seed=seed,
               variants=metrics, coverage={"train": train.coverage, "dev": dev.coverage},
               counts={"train": len(train.margin), "dev": len(dev.margin)}, test_used_during_training=False))


def evaluate_seed(protocol, seed, variants, settings, output):
    data_dir = data_directory(protocol, seed)
    vocabulary = IdentityVocab.from_dict(shared.read(output / "vocabulary.json"))
    previous = [pd.read_parquet(data_dir / f"{name}_audit.parquet", columns=["game_id", "game_date"])
                for name in ("train", "dev")]
    test = shared.load_split(data_dir, "test")
    if any(set(table.game_id) & set(test.audit.game_id) for table in previous):
        raise ValueError("Test games overlap with training or validation")
    if protocol == "chronological" and previous[1].game_date.max() >= test.audit.game_date.min():
        raise ValueError("Chronological validation dates must precede test dates")
    test, _ = split_with_identities(data_dir, "test", test, vocabulary)
    save_predictions(output, "test", test, variants, settings)
    write_json(output / "test_coverage.json", test.coverage)


def run(output, protocols, variants, settings, workers):
    if "baseline" not in variants or len(set(variants)) != len(variants):
        raise ValueError("Include baseline and use distinct variants")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), Path(__file__).with_name("model.py"), Path(shared_identity.__file__),
             Path(shared_identity.__file__).with_name("data.py"),
             Path(shared_identity.__file__).with_name("model.py"))
    specification = dict(protocols=list(protocols), variants=list(variants), settings=asdict(settings),
                         seeds=list(SEEDS), source_sha256={str(path): file_hash(path) for path in files})
    manifest = output / "experiment.json"
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires the same source and settings")
    write_json(manifest, specification)
    jobs = [(protocol, seed, output / protocol / f"seed_{seed}") for protocol in protocols for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, protocol, seed, variants, settings, path)
                 for protocol, seed, path in jobs]
        for task in tasks:
            task.result()

    paths = [folder / name for _, _, folder in jobs for name in
             ("fit.json", "vocabulary.json", "dev_predictions.npz", *(f"{arm}.pt" for arm in variants))]
    freeze = output / "frozen_models.json"
    if not freeze.exists():
        write_json(freeze, dict(files_sha256={str(path): file_hash(path) for path in paths}))
    shared.check_frozen(output)
    torch.set_num_threads(settings.threads)
    for protocol, seed, folder in jobs:
        evaluate_seed(protocol, seed, variants, settings, folder)
    shared.check_frozen(output)
    from experiments.whole_game_identity_ablation.report import write_report
    for protocol in protocols:
        write_report(output / protocol, SEEDS, variants, include_ridge=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("both", *PROTOCOLS), default="both")
    parser.add_argument("--variants", choices=(*VARIANTS, *OPTIONAL_VARIANTS), nargs="+", default=VARIANTS)
    parser.add_argument("--workers", type=int, default=6)
    for name, value in asdict(shared_identity.Settings(threads=1)).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = vars(parser.parse_args())
    output, protocol = args.pop("output"), args.pop("protocol")
    variants, workers = args.pop("variants"), args.pop("workers")
    settings = shared_identity.Settings(**args)
    if min(settings.epochs, settings.patience, settings.batch_size, settings.learning_rate,
           settings.threads, workers) <= 0 or settings.min_delta < 0:
        parser.error("Training settings must be positive")
    run(output, PROTOCOLS if protocol == "both" else (protocol,), tuple(variants), settings, workers)


if __name__ == "__main__":
    main()
