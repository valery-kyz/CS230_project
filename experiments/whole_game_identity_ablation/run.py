"""Compare player and team identity on a shared ridge plus co-play baseline."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import multiprocessing
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons.historical import DATA_HISTORICAL, HISTORICAL
from experiments.whole_game_training_seasons import ridge_residual as ridge
from experiments.whole_game_training_seasons.run import DATA, OUTPUT
from model.common import file_hash, write_json
from whole_game.models.train import roster_difference

from .data import IdentityVocab, load_identities
from .model import IdentityCorrection


SEEDS = (42, 43, 44)
FIRST_VARIANTS = ("baseline", "player_8d", "franchise", "franchise_season")
ALL_VARIANTS = (*FIRST_VARIANTS, "player_scalar")


@dataclass(frozen=True)
class Settings:
    epochs: int = shared.SETTINGS["epochs"]
    patience: int = shared.SETTINGS["patience"]
    batch_size: int = shared.SETTINGS["batch_size"]
    learning_rate: float = shared.SETTINGS["learning_rate"]
    min_delta: float = shared.SETTINGS["min_delta"]
    threads: int = 2


class Split(NamedTuple):
    features: tuple[torch.Tensor, ...]
    identities: tuple[torch.Tensor, ...]
    offset: np.ndarray
    game_ids: np.ndarray
    source_indices: np.ndarray
    margin: np.ndarray

    @property
    def coverage(self):
        return {
            "known_player_slots": float(sum((ids > 0).sum() for ids in self.identities[:2])
                                        / sum((weights > 0).sum() for weights in self.features[2:4])),
            "known_franchise_slots": float(torch.cat(self.identities[2:4]).gt(0).float().mean()),
            "known_team_season_slots": float(torch.cat(self.identities[4:6]).gt(0).float().mean()),
        }


def sources(protocol, seed):
    if protocol == "chronological":
        return DATA_HISTORICAL, HISTORICAL / "ridge"
    arm = Path("all_six") / f"seed_{seed}"
    return DATA / arm, OUTPUT / "baselines" / arm / f"ridge_seed{seed}"


def make_split(data_dir, name, data, offset, vocab=None):
    ids, vocab = load_identities(data_dir, name, data, vocab)
    features = tuple(torch.from_numpy(value) for value in shared.win_api.inputs(data, "attention"))
    identities = tuple(torch.from_numpy(np.ascontiguousarray(value)) for value in (
        ids.home_player, ids.away_player, ids.team[:, 0], ids.team[:, 1],
        ids.team_season[:, 0], ids.team_season[:, 1],
    ))
    return Split(features, identities, offset, data.audit.game_id.astype(str).to_numpy(dtype=str),
                 data.source_indices, data.score), vocab


def log_loss(scores, margins):
    return float(np.logaddexp(0., -np.where(margins > 0, 1., -1.) * scores).mean())


@torch.inference_mode()
def predict(model, data, batch_size, *, mask_identity=False):
    model.eval()
    logits = []
    for start in range(0, len(data.margin), batch_size):
        rows = slice(start, start + batch_size)
        identities = tuple(value[rows] for value in data.identities)
        if mask_identity:
            identities = tuple(torch.zeros_like(value) for value in identities)
        correction = model(*(value[rows] for value in data.features), *identities)
        logits.append(correction)
    correction = torch.cat(logits).numpy()
    if not np.isfinite(correction).all():
        raise FloatingPointError("Nonfinite attention correction")
    return data.offset + correction


@torch.inference_mode()
def check_swap(model, data):
    model.eval()
    h, a, mh, ma, hh, aa, ha = (value[:16] for value in data.features)
    ph, pa, th, ta, sh, sa = (value[:16] for value in data.identities)
    original = model(h, a, mh, ma, hh, aa, ha, ph, pa, th, ta, sh, sa)
    reversed_teams = model(a, h, ma, mh, aa, hh, ha.transpose(1, 2), pa, ph, ta, th, sa, sh,
                           venue_sign=-1.)
    torch.testing.assert_close(original, -reversed_teams, atol=2e-6, rtol=2e-6)
    return float((original + reversed_teams).abs().max())


def fit_variant(variant, seed, train, dev, vocab, settings, output):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    config = dict(architecture="attention", model_config=shared.VARIANTS["cross_coplay"]["model"],
                  objective="bce", margin_scale=float(np.std(train.margin, dtype=float)))
    players, franchises, seasons = vocab.sizes
    model = IdentityCorrection(config, variant, num_players=players - 1,
                               num_franchises=franchises - 1, num_team_seasons=seasons - 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    outcomes = torch.from_numpy((train.margin > 0).astype(np.float32))
    offsets = torch.from_numpy(train.offset.astype(np.float32))
    if not np.array_equal(predict(model, dev, settings.batch_size), dev.offset):
        raise ValueError("The initial hybrid must predict the uncorrected ridge score")
    best_loss, significant_loss = log_loss(dev.offset, dev.margin), float("inf")
    best_epoch, stale = 0, 0
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=log_loss(train.offset, train.margin), dev_log_loss=best_loss)]
    started = monotonic()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(train.margin), generator=order).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = offsets[batch] + model(*(value[batch] for value in train.features),
                                            *(value[batch] for value in train.identities))
            loss = F.binary_cross_entropy_with_logits(logits, outcomes[batch])
            (loss + model.regularization()).backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        dev_loss = log_loss(predict(model, dev, settings.batch_size), dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total_loss / len(train.margin), dev_log_loss=dev_loss))
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if dev_loss < significant_loss - settings.min_delta:
            significant_loss, stale = dev_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= settings.patience:
            print(f"Seed {seed} {variant} epoch {epoch:02d} dev loss {dev_loss:.5f}, "
                  f"best {best_loss:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= settings.patience:
            break

    model.load_state_dict(best_state)
    masked = predict(model, dev, settings.batch_size, mask_identity=True)
    diagnostics = {"dev_masked_delta_log_loss": log_loss(masked, dev.margin) - best_loss}
    metadata = dict(best_epoch=best_epoch, history=history,
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    swap_max_abs_logit_error=check_swap(model, dev), diagnostics=diagnostics)
    if variant == "player_8d":
        with torch.inference_mode():
            ratio = model.projected_identity_ratio(*dev.features[:4], *dev.identities[:2])
            diagnostics["id_scale_ratio"] = float(ratio.median())
    torch.save(dict(config=model.config, state_dict=best_state, epoch=best_epoch), output / f"{variant}.pt")
    write_json(output / f"{variant}_fit.json", metadata)
    return metadata


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = IdentityCorrection(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def save_predictions(output, split, data, variants, settings):
    predictions = {name: predict(restore(output / f"{name}.pt"), data, settings.batch_size)
                   for name in variants}
    np.savez_compressed(output / f"{split}_predictions.npz",
                        game_ids=data.game_ids, source_indices=data.source_indices,
                        target_margin=data.margin, ridge=data.offset, **predictions)


def fit_seed(protocol, seed, variants, settings, output):
    shared.configure_runtime("cpu", seed, settings.threads)
    data_dir, ridge_dir = sources(protocol, seed)
    train, dev = (shared.load_split(data_dir, split) for split in ("train", "dev"))
    shared.disjoint(dict(train=train, dev=dev))
    with np.load(ridge_dir / "best.npz", allow_pickle=False) as saved:
        coef, bias = saved["coefficient"], saved["intercept"]
    train_ridge, folds = ridge.crossfit_ridge(roster_difference(train), train.score, seed)
    scale = ridge.win_scale(train_ridge, train.score > 0)
    train, vocabulary = make_split(data_dir, "train", train, scale * train_ridge)
    dev_ridge = ridge.frozen_ridge(ridge_dir, dev, "dev", coef, bias)
    dev, _ = make_split(data_dir, "dev", dev, scale * dev_ridge, vocabulary)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "vocabulary.json", vocabulary.to_dict())
    np.savez(output / "ridge_offset.npz", coefficient=coef, intercept=bias, logit_scale=scale, fold_ids=folds)
    metrics = {}
    for arm in variants:
        checkpoint, metadata = output / f"{arm}.pt", output / f"{arm}_fit.json"
        metrics[arm] = (shared.read(metadata) if checkpoint.exists() and metadata.exists()
                        else fit_variant(arm, seed, train, dev, vocabulary, settings, output))
    save_predictions(output, "dev", dev, variants, settings)
    write_json(output / "fit.json", dict(protocol=protocol, seed=seed,
               variants=metrics, coverage={"train": train.coverage, "dev": dev.coverage},
               counts={"train": len(train.margin), "dev": len(dev.margin)}))


def evaluate_seed(protocol, seed, variants, settings, output):
    data_dir, ridge_dir = sources(protocol, seed)
    vocabulary = IdentityVocab.from_dict(shared.read(output / "vocabulary.json"))
    train_ids = set(pd.read_parquet(data_dir / "train_audit.parquet", columns=["game_id"]).game_id)
    test = shared.load_split(data_dir, "test")
    with np.load(output / "dev_predictions.npz", allow_pickle=False) as dev:
        if set(test.audit.game_id) & (train_ids | set(dev["game_ids"])):
            raise ValueError("Test games cross partitions")
    with np.load(output / "ridge_offset.npz", allow_pickle=False) as saved:
        coef, bias, scale = saved["coefficient"], saved["intercept"], saved["logit_scale"]
    margin = ridge.frozen_ridge(ridge_dir, test, "test", coef, bias)
    test, _ = make_split(data_dir, "test", test, scale * margin, vocabulary)
    save_predictions(output, "test", test, variants, settings)
    write_json(output / "test_coverage.json", test.coverage)


def run(output, protocol, variants, settings, workers):
    if "baseline" not in variants or len(set(variants)) != len(variants):
        raise ValueError("Require baseline and distinct comparison arms")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    sources_sha = {name: file_hash(Path(__file__).with_name(name)) for name in ("data.py", "model.py", "run.py")}
    specification = dict(protocol=protocol, variants=list(variants), settings=asdict(settings),
                         seeds=list(SEEDS), source_sha256=sources_sha)
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires identical source and settings")
    write_json(manifest, specification)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [pool.submit(fit_seed, protocol, seed, variants, settings, output / f"seed_{seed}") for seed in SEEDS]
        for result in results:
            result.result()
    paths = [output / f"seed_{seed}" / name for seed in SEEDS for name in
             ("fit.json", "vocabulary.json", "ridge_offset.npz", "dev_predictions.npz",
              *(f"{arm}.pt" for arm in variants))]
    freeze = output / "frozen_models.json"
    if not freeze.exists():
        write_json(freeze, dict(files_sha256={str(path): file_hash(path) for path in paths}))
    shared.check_frozen(output)
    torch.set_num_threads(settings.threads)
    for seed in SEEDS:
        evaluate_seed(protocol, seed, variants, settings, output / f"seed_{seed}")
    shared.check_frozen(output)
    from .report import write_report
    write_report(output, SEEDS, variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("chronological", "shuffled"), default="chronological")
    parser.add_argument("--variants", choices=ALL_VARIANTS, nargs="+", default=FIRST_VARIANTS)
    parser.add_argument("--workers", type=int, default=3)
    for name, value in asdict(Settings()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = vars(parser.parse_args())
    output, protocol = args.pop("output"), args.pop("protocol")
    variants, workers = args.pop("variants"), args.pop("workers")
    settings = Settings(**args)
    if min(settings.epochs, settings.patience, settings.batch_size, settings.learning_rate,
           settings.threads, workers) <= 0 or settings.min_delta < 0:
        parser.error("Training settings must be positive")
    run(output, protocol, tuple(variants), settings, workers)


if __name__ == "__main__":
    main()
