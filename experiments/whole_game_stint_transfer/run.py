"""Test frozen whole-game attention as a representation for five-on-five stints."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR, check_audit_split_separation
from experiments.stints_ridge_pairs.model import duration_huber_loss
from experiments.stints_ridge_pairs.run import design_matrix, evaluate, loss_values, paired_intervals, plot_history, write_report
from experiments.stints_system_improvements.types import DEFAULT_CONTEXT_OUTPUT, load_context_offsets
from whole_game.models.win_model import WinModel

from .data import DEFAULT_WHOLE_GAME_DATA_DIR, load_transfer_split
from .model import DEFAULT_CHECKPOINT, extract_stint_features, load_transfer_model, score_stint_features


LABELS = {
    "ridge": "Context-aware ridge",
    "random": "Random frozen attention",
    "projection_only": "Whole-game projection only",
    "uniform": "Frozen blocks with uniform attention",
    "learned": "Frozen learned attention",
}


@dataclass(frozen=True)
class Settings:
    batch_size: int = 2024
    extraction_batch_size: int = 1024
    epochs: int = 18
    patience: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    threads: int = 4


def reverse_parties(features):
    home, away, difference, product = features.chunk(4, dim=-1)
    return torch.cat((away, home, -difference, product), dim=-1)


class StintReadout(nn.Module):
    """Fit a signed correction in points per minute from frozen team summaries."""

    def __init__(self, train):
        super().__init__()
        mean = train.mean(dim=0)
        second_moment = train.square().mean(dim=0)
        # Standardize using both team orders, always on training rows only.
        location = (mean + reverse_parties(mean)) * .5
        home, away, difference, product = second_moment.chunk(4)
        moments = torch.cat(((home + away) * .5, (home + away) * .5, difference, product))
        self.register_buffer("location", location)
        self.register_buffer("scale", (moments - location.square()).clamp_min(1e-8).sqrt())
        self.score = nn.Sequential(nn.Linear(train.shape[1], 32), nn.GELU(),
                                   nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, features):
        ordered = torch.cat((features, reverse_parties(features)), dim=0)
        forward, reverse = self.score((ordered - self.location) / self.scale).flatten().chunk(2)
        return .5 * (forward - reverse)


def verify_checkpoint(checkpoint, whole_game_data):
    config = json.loads((checkpoint.parent / "config.json").read_text())
    if (config.get("variant") != "ridge_residual" or config.get("training_seasons") != "historical"
            or config.get("test_used_during_training") is not False
            or Path(config["data_dir"]).resolve() != whole_game_data.resolve()):
        raise ValueError("Use the frozen historical whole-game hybrid and its prepared data")
    manifest = json.loads((checkpoint.parent.parent / "frozen_models.json").read_text())
    recorded = manifest["files_sha256"]
    for name in ("best.pt", "config.json", "ridge_offset.npz"):
        path = checkpoint.parent / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if recorded.get(str(path.resolve())) != digest:
            raise ValueError(f"Frozen whole-game source differs from the recorded file at {path}")


def verify_game_partitions(data_dir, whole_game_data, splits):
    check_audit_split_separation(data_dir, splits=splits)
    for split in splits:
        stint_games = pd.read_parquet(data_dir / f"{split}_audit.parquet", columns=["game_id"])
        whole_game = pd.read_parquet(whole_game_data / f"{split}_audit.parquet", columns=["game_id"])
        if not set(whole_game.game_id.astype(str)) <= set(stint_games.game_id.astype(str)):
            raise ValueError(f"{split}: whole-game and stint game partitions do not match")


def make_features(source, random_source, split, settings):
    values = {}
    for arm in LABELS:
        if arm == "ridge":
            continue
        started = monotonic()
        backbone, mode = (random_source, "learned") if arm == "random" else (source, arm)
        outputs = extract_stint_features(backbone, split, mode, settings.extraction_batch_size)
        if outputs.shape != (len(split), 128) or outputs.dtype != np.float32 or not np.isfinite(outputs).all():
            raise ValueError(f"{arm}: invalid frozen features for {split.split}")
        values[arm] = torch.from_numpy(outputs)
        print(f"{split.split} {arm}: {len(outputs):,} stints ({monotonic() - started:.1f}s)", flush=True)
    return values


@torch.inference_mode()
def predict(model, features, split, offset, batch_size):
    model.eval()
    correction = torch.cat([model(batch) for batch in features.split(batch_size)]).numpy()
    predicted = split.minutes * (offset + correction)
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite corrected margin")
    return predicted


def fit_head(arm, seed, output, train, dev, train_features, dev_features, offsets, settings):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = StintReadout(train_features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    target = torch.from_numpy(train.margin)
    minutes = torch.from_numpy(train.minutes)
    train_rate = torch.from_numpy(offsets["train"])
    history = [dict(epoch=0, **{
        f"{split.split}_loss": float(loss_values(offsets[split.split] * split.minutes, split.margin, split.minutes).mean())
        for split in (train, dev)
    })]
    best_loss = float("inf")
    best_epoch = 0
    best = None
    for epoch in range(1, settings.epochs + 1):
        model.train()
        total = 0.
        order = torch.randperm(len(train), generator=shuffle)
        for rows in order.split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = minutes[rows] * (train_rate[rows] + model(train_features[rows]))
            loss = duration_huber_loss(prediction, target[rows], minutes[rows])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        predicted = predict(model, dev_features, dev, offsets["dev"], settings.batch_size)
        dev_loss = float(loss_values(predicted, dev.margin, dev.minutes).mean())
        history.append(dict(epoch=epoch, train_loss=total / len(train), dev_loss=dev_loss))
        print(f"seed {seed}  {arm}  epoch {epoch}  dev Huber {dev_loss:.6f}", flush=True)
        if dev_loss < best_loss:
            best_epoch, best_loss = epoch, dev_loss
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best)
    torch.save({"state_dict": best, "arm": arm, "epoch": best_epoch}, output / f"{arm}.pt")
    return model, best_epoch, history


def zero_shot_logits(source, checkpoint, split, inputs):
    # Reuse the full-game ridge and full-game winner head, with five players per team.
    with np.load(checkpoint.parent / "ridge_offset.npz", allow_pickle=False) as saved:
        baseline = (design_matrix(split) @ saved["coefficient"] + saved["intercept"]) * saved["logit_scale"]
    return baseline + score_stint_features(source, inputs.numpy())


def run(data_dir, whole_game_data, checkpoint, offset_dir, output, seeds, settings):
    if not seeds or len(set(seeds)) != len(seeds) or min(
        settings.batch_size, settings.extraction_batch_size, settings.epochs, settings.patience, settings.threads,
    ) < 1:
        raise ValueError("Supply distinct seeds and positive training sizes")
    torch.set_num_threads(settings.threads)
    verify_checkpoint(checkpoint, whole_game_data)
    verify_game_partitions(data_dir, whole_game_data, ("train", "dev"))
    source = load_transfer_model(checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        random_source = WinModel(**source.config).eval().requires_grad_(False)
    output.mkdir(parents=True, exist_ok=False)
    splits = {name: load_transfer_split(data_dir, whole_game_data, name) for name in ("train", "dev")}
    features = {name: make_features(source, random_source, split, settings) for name, split in splits.items()}
    fitted = {}
    for seed in seeds:
        folder = output / f"seed_{seed}"
        folder.mkdir()
        offsets = {name: load_context_offsets(offset_dir, split, seed)["ridge_context_rate"]
                   for name, split in splits.items()}
        models, epochs, histories = {}, {}, {}
        for arm in features["train"]:
            models[arm], epochs[arm], histories[arm] = fit_head(
                arm, seed, folder, splits["train"], splits["dev"], features["train"][arm],
                features["dev"][arm], offsets, settings,
            )
        fitted[seed] = models, epochs, histories
    del features["train"]

    verify_game_partitions(data_dir, whole_game_data, ("train", "dev", "test"))
    splits["test"] = load_transfer_split(data_dir, whole_game_data, "test")
    features["test"] = make_features(source, random_source, splits["test"], settings)
    zero_shot = {}
    for name in ("dev", "test"):
        split = splits[name]
        logits = zero_shot_logits(source, checkpoint, split, features[name]["learned"])
        decided = split.margin != 0
        zero_shot[name] = dict(non_ties=int(decided.sum()), accuracy=float(np.mean((logits[decided] > 0)
                                                                                  == (split.margin[decided] > 0))))
    for seed, (models, epochs, histories) in fitted.items():
        folder = output / f"seed_{seed}"
        metrics = {arm: {} for arm in LABELS}
        for name in ("dev", "test"):
            split = splits[name]
            offset = load_context_offsets(offset_dir, split, seed)["ridge_context_rate"]
            baseline = split.minutes * offset
            predictions = {"ridge": baseline}
            predictions.update({arm: predict(model, features[name][arm], split, offset, settings.batch_size)
                                for arm, model in models.items()})
            for arm, values in predictions.items():
                metrics[arm][name] = evaluate(split, values, baseline)
            np.savez_compressed(folder / f"{name}_predictions.npz", **predictions,
                                game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str),
                                margin=split.margin, duration_seconds=split.duration_seconds)
        intervals = paired_intervals(splits["test"], predictions, seed)
        learning_gain = paired_intervals(splits["test"], {"ridge": predictions["uniform"], "learned": predictions["learned"]}, seed)
        intervals["learned_vs_uniform"] = learning_gain["learned_vs_ridge"]
        result = dict(
            checkpoint=str(checkpoint.resolve()), frozen_backbone=True, random_backbone_seed=42,
            settings=asdict(settings) | {"seed": seed}, best_epochs=epochs, histories=histories,
            splits={name: dict(stints=len(split), games=len(np.unique(split.game_ids)),
                               first_date=str(split.dates.min())[:10], last_date=str(split.dates.max())[:10])
                    for name, split in splits.items()},
            zero_shot=zero_shot, metrics=metrics, paired_test_intervals=intervals,
        )
        (folder / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        plot_history(folder, histories, LABELS)
        write_report(folder, result, LABELS, "Frozen whole-game attention for stint margins")
    print(f"Results written to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--whole-game-data", type=Path, default=DEFAULT_WHOLE_GAME_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--offset-dir", type=Path, default=DEFAULT_CONTEXT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43))
    defaults = Settings()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = vars(parser.parse_args())
    run(*(args.pop(key) for key in ("data_dir", "whole_game_data", "checkpoint", "offset_dir", "output_dir", "seeds")),
        Settings(**args))


if __name__ == "__main__":
    main()
