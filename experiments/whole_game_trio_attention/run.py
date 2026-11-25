"""Add a teammate-trio correction to frozen whole-game winner logits."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons.historical import DATA_HISTORICAL, HISTORICAL
from experiments.whole_game_training_seasons.run import DATA, OUTPUT

from .data import DEFAULT_STINT_DATA_DIR, load_trio_arrays, read_trio_lookup
from .model import TrioCorrection
from .report import write_report


ARMS = {"trio_uniform": False, "trio_seconds": True}
PROTOCOL_SEEDS = {"shuffled": (42, 43, 44), "chronological": (42,)}


@dataclass(frozen=True)
class Settings:
    epochs: int = 25
    patience: int = 6
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    attention_dropout: float = 0.0
    threads: int = 4


class TrioSplit(NamedTuple):
    projected: torch.Tensor
    minute_shares: torch.Tensor
    trio_ids: torch.Tensor
    seconds: torch.Tensor
    offset: np.ndarray
    game_ids: np.ndarray
    source_indices: np.ndarray
    margin: np.ndarray

    def inputs(self, rows):
        return tuple(value[rows] for value in self[:4])


def reference_paths(protocol, seed):
    if protocol == "chronological":
        return DATA_HISTORICAL, HISTORICAL / "ridge_residual", HISTORICAL, "historical"
    relative = Path("all_six") / f"seed_{seed}"
    root = OUTPUT / "ridge_residual"
    return DATA / relative, root / relative, root, "all_six"


def verify_reference(data_dir, reference, frozen_root, training_seasons, seed):
    config = json.loads((reference / "config.json").read_text())
    if (config.get("variant") != "ridge_residual" or config.get("seed") != seed
            or config.get("training_seasons") != training_seasons
            or config.get("test_used_during_training") is not False
            or Path(config["data_dir"]).resolve() != data_dir.resolve()):
        raise ValueError(f"Wrong frozen hybrid reference at {reference}")
    manifest = json.loads((frozen_root / "frozen_models.json").read_text())["files_sha256"]
    for name in ("best.pt", "config.json", "train_predictions.npz", "dev_predictions.npz"):
        path = reference / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != manifest.get(str(path.resolve())):
            raise ValueError(f"Frozen hybrid source differs from its recorded digest at {path}")


@torch.no_grad()
def prepare_split(model, data, split, reference, lookup):
    game_ids = data.audit.game_id.astype(str).to_numpy(dtype=str)
    with np.load(reference / f"{split}_predictions.npz", allow_pickle=False) as old:
        for name, actual in (
            ("game_ids", game_ids), ("source_indices", data.source_indices), ("target_margin", data.score),
        ):
            np.testing.assert_array_equal(old[name], actual)
        offset = old["logits"].astype(np.float64)
        if offset.shape != (len(game_ids),) or not np.isfinite(offset).all():
            raise ValueError("Invalid baseline logits")
        np.testing.assert_allclose(offset, old["ridge_base_logit"] + old["correction_logit"], atol=1e-9)
        # Replay the frozen attention correction on a sample to verify its saved offset.
        sample = [value[:64] for value in shared.win_api.inputs(data, "attention")]
        replay, _ = shared.win_api.infer(model, sample)
        np.testing.assert_allclose(replay, old["correction_logit"][:len(replay)], atol=2e-5, rtol=2e-5)
    indices, seconds = load_trio_arrays(data, lookup)
    weights = torch.from_numpy(np.stack((data.home_weights, data.away_weights), axis=1))
    projection = model.backbone.projection
    players = torch.stack([projection(torch.from_numpy(value)) for value in (data.home, data.away)], dim=1)
    if players.shape[:-1] != weights.shape or players.shape[-1] != 32:
        raise ValueError("The saved player projection and minute weights must match")
    trio_count = int(np.count_nonzero(seconds))
    print(f"  {split}: {len(game_ids):,} games, {trio_count:,} team trios", flush=True)
    return TrioSplit(players, weights, torch.from_numpy(indices), torch.from_numpy(seconds),
                     offset, game_ids, data.source_indices, data.score)


def log_loss(scores, margins):
    return float(np.logaddexp(0.0, -np.where(margins > 0, 1., -1.) * scores).mean())


@torch.no_grad()
def predict(model, data, batch_size):
    model.eval()
    correction = torch.cat([
        model(*data.inputs(slice(start, start + batch_size)))
        for start in range(0, len(data.margin), batch_size)
    ]).numpy()
    if not np.isfinite(correction).all():
        raise FloatingPointError("The trio model produced a nonfinite correction")
    return data.offset + correction


def fit(arm, time_prior, seed, train, dev, settings, output, label):
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)
    model = TrioCorrection(time_prior=time_prior, attention_dropout=settings.attention_dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    target = torch.from_numpy((train.margin > 0).astype(np.float32))
    offset = torch.from_numpy(train.offset.astype(np.float32))
    history = [dict(
        epoch=0, train_log_loss=log_loss(train.offset, train.margin),
        dev_log_loss=log_loss(dev.offset, dev.margin),
    )]
    model.eval()
    with torch.no_grad():
        initial = model(*train.inputs(slice(0, min(8, len(target)))))
    if not torch.all(initial == 0):
        raise ValueError("The new trio branch must start with no correction to the frozen logits")
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, settings.epochs + 1):
        started = monotonic()
        model.train()
        total = 0.0
        for rows in torch.randperm(len(target), generator=order_rng).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            scores = offset[rows] + model(*train.inputs(rows))
            loss = F.binary_cross_entropy_with_logits(scores, target[rows])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{label} {arm}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        dev_loss = log_loss(predict(model, dev, settings.batch_size), dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total / len(target), dev_log_loss=dev_loss))
        print(f"{label} {arm} epoch {epoch:02d}  train {history[-1]['train_log_loss']:.6f}  "
              f"dev {dev_loss:.6f}  ({monotonic() - started:.1f}s)", flush=True)
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    torch.save(dict(time_prior=time_prior, attention_dropout=settings.attention_dropout,
                    state_dict=best_state, epoch=best_epoch), output / f"{arm}.pt")
    return model, best_epoch, history


def fit_protocol(protocol, seed, lookup, output, settings):
    data_dir, reference, frozen_root, training_seasons = reference_paths(protocol, seed)
    verify_reference(data_dir, reference, frozen_root, training_seasons, seed)
    output.mkdir(parents=True, exist_ok=False)
    label = f"{protocol}, seed {seed}"
    print(f"Preparing {label}", flush=True)
    frozen = shared.restore("cross_coplay", reference / "best.pt").requires_grad_(False)
    source = {name: shared.load_split(data_dir, name) for name in ("train", "dev")}
    shared.disjoint(source)
    split = {name: prepare_split(frozen, data, name, reference, lookup) for name, data in source.items()}
    del source
    models, epochs, histories = {}, {}, {}
    for arm, time_prior in ARMS.items():
        models[arm], epochs[arm], histories[arm] = fit(
            arm, time_prior, seed, split["train"], split["dev"], settings, output, label,
        )

    test = shared.load_split(data_dir, "test")
    test_games = set(test.audit.game_id.astype(str))
    if any(test_games.intersection(split[name].game_ids) for name in ("train", "dev")):
        raise ValueError(f"{label}: test games overlap with training or development games")
    split["test"] = prepare_split(frozen, test, "test", reference, lookup)
    for name in ("dev", "test"):
        data = split[name]
        predictions = {arm: predict(model, data, settings.batch_size) for arm, model in models.items()}
        np.savez_compressed(
            output / f"{name}_predictions.npz", game_ids=data.game_ids, source_indices=data.source_indices,
            target_margin=data.margin, ridge_pairwise=data.offset, **predictions,
        )
    result = dict(
        protocol=protocol, seed=seed, data_dir=str(data_dir.resolve()), reference_dir=str(reference.resolve()),
        settings=asdict(settings), split_game_counts={name: len(data.margin) for name, data in split.items()},
        selected_epochs=epochs, histories=histories,
    )
    (output / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved completed {label} results in {output}", flush=True)


def run(stint_data_dir, output, protocols, settings):
    if min(settings.epochs, settings.patience, settings.batch_size, settings.threads) < 1:
        raise ValueError("Batch size, epochs, patience and threads must be positive")
    if not np.isfinite(settings.attention_dropout) or not 0 <= settings.attention_dropout < 1:
        raise ValueError("Attention dropout must be finite and in [0, 1)")
    torch.set_num_threads(settings.threads)
    output.mkdir(parents=True, exist_ok=False)
    lookup = read_trio_lookup(stint_data_dir)
    for protocol in protocols:
        for seed in PROTOCOL_SEEDS[protocol]:
            fit_protocol(protocol, seed, lookup, output / protocol / f"seed_{seed}", settings)
    write_report(output, protocols={protocol: PROTOCOL_SEEDS[protocol] for protocol in protocols})
    print(f"Comparison written to {output}", flush=True)


def main():
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stint-data-dir", type=Path, default=DEFAULT_STINT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=("both", *PROTOCOL_SEEDS), default="both")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--attention-dropout", type=float, default=defaults.attention_dropout)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = vars(parser.parse_args())
    protocol = args.pop("protocol")
    run(args.pop("stint_data_dir"), args.pop("output_dir"),
        tuple(PROTOCOL_SEEDS) if protocol == "both" else (protocol,), Settings(**args))


if __name__ == "__main__":
    main()
