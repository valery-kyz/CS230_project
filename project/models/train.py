"""Train either BCE MLP; select the best checkpoint using dev BCE only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .whole_game.network import WholeGameMLP
from .stints.network import StintMLP

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"whole_game": WholeGameMLP, "stints": StintMLP}
INPUTS = {"whole_game": ("home", "away", "home_weights", "away_weights"),
          "stints": ("home", "away", "context")}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_split(directory, split, kind):
    """Load one explicit split, retaining duration as audit data only."""
    with np.load(Path(directory)/f"{split}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    expected = set(INPUTS[kind]) | ({"score"} if kind == "whole_game" else {"margin", "target", "duration_seconds"})
    if set(arrays) != expected or any(v.dtype != np.float32 for v in arrays.values()):
        raise ValueError(f"{split}: unexpected archive fields or dtype")
    home, away = arrays["home"], arrays["away"]
    margin = arrays["score" if kind == "whole_game" else "margin"]
    summary_path = Path(directory)/"summary.json"
    summary = read(summary_path) if summary_path.exists() else {}
    keep_all = kind == "stints" and summary.get("stint_policy", "filtered") == "all"
    if (home.ndim != 3 or home.shape != away.shape or len(home) == 0 or margin.shape != (len(home),)
            or not np.isfinite(margin).all() or (not keep_all and np.any(margin == 0))):
        raise ValueError(f"{split}: require matching teams and nonempty decisive margins")
    if kind == "whole_game":
        for key, players in (("home_weights", home), ("away_weights", away)):
            weights = arrays[key]
            if (weights.shape != players.shape[:2] or not np.isfinite(weights).all()
                    or np.any(weights < 0) or np.any(weights.sum(1) <= 0)
                    or not np.isfinite(players[weights > 0]).all()):
                raise ValueError(f"{split}: invalid active features or minute weights")
    else:
        target = np.where(margin > 0, 1., np.where(margin < 0, 0., .5)).astype(np.float32)
        if (home.shape[1] != 5 or arrays["context"].shape != (len(home), 2)
                or arrays["target"].shape != margin.shape or arrays["duration_seconds"].shape != margin.shape
                or any(not np.isfinite(v).all() for v in arrays.values())
                or np.any(arrays["duration_seconds"] <= 0)
                or (not keep_all and np.any(arrays["duration_seconds"] < summary.get("min_stint_seconds", 60)))
                or not np.array_equal(arrays["target"], target)):
            raise ValueError(f"{split}: invalid stint features, context, duration, or labels")
    if kind == "whole_game":
        arrays["target"] = (margin > 0).astype(np.float32)
    return arrays


def check_split_games(directory, splits=("train", "dev")):
    """Check game separation and chronology when preparation audits are present."""
    import pandas as pd
    previous, latest = set(), None
    for split in splits:
        path = Path(directory)/f"{split}_audit.parquet"
        if not path.exists():
            raise ValueError(f"Missing game assignment audit: {path}")
        audit = pd.read_parquet(path, columns=["game_id", "game_date"])
        games = set(audit.game_id.astype(str))
        dates = pd.to_datetime(audit.game_date, errors="raise")
        if not games or previous & games or dates.isna().any() or (latest is not None and dates.min() < latest):
            raise ValueError("Splits must be chronological and disjoint by game")
        previous |= games
        latest = dates.max()


def batch(data, index, device, kind):
    return [torch.as_tensor(np.ascontiguousarray(data[key][index]), dtype=torch.float32, device=device)
            for key in (*INPUTS[kind], "target")]


@torch.no_grad()
def predict_logits(model, data, kind, batch_size=256):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    device = next(model.parameters()).device
    result = []
    for start in range(0, len(data["target"]), batch_size):
        *inputs, _ = batch(data, slice(start, start+batch_size), device, kind)
        result.append(model(*inputs).cpu().numpy())
    logits = np.concatenate(result)
    if not np.isfinite(logits).all():
        raise ValueError("Model produced nonfinite logits")
    return logits


def metrics(logits, target):
    z, y = np.asarray(logits, float), np.asarray(target, float)
    if z.ndim != 1 or z.shape != y.shape or not len(z) or not np.isfinite(z).all() or not np.isin(y, [0, .5, 1]).all():
        raise ValueError("Require aligned finite logits and win/tie/loss targets")
    decisive = y != .5
    return dict(examples=len(y), bce=float(np.mean(np.logaddexp(0., z)-y*z)),
                accuracy=float(np.mean((z[decisive] > 0) == y[decisive])) if decisive.any() else None,
                accuracy_examples=int(decisive.sum()), ties=int((~decisive).sum()))


def load_model(checkpoint, device="cpu"):
    """Restore a checkpoint path or an already loaded checkpoint dictionary."""
    saved = checkpoint if isinstance(checkpoint, dict) else torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model = MODELS[saved["model"]](**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device=device, dtype=torch.float32).eval()


def loss_plot(rows, destination, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for split in ("train", "dev"):
        ax.plot([r["epoch"] for r in rows], [r[f"{split}_bce"] for r in rows], label=split.capitalize())
    ax.axvline(best_epoch, color="0.55", ls="--", lw=1, label=f"Best dev epoch: {best_epoch}")
    ax.set(xlabel="Epoch", ylabel="BCE per example", title="Learning curves")
    ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(destination, dpi=150); plt.close(fig)


def run(kind, directory, output, config):
    if (any(isinstance(config[k], bool) or not isinstance(config[k], int) or config[k] < 1
            for k in ("epochs", "batch_size", "patience", "threads"))
            or not np.isfinite([config[k] for k in ("learning_rate", "min_delta", "weight_decay")]).all()
            or config["learning_rate"] <= 0 or config["min_delta"] < 0 or config["weight_decay"] < 0):
        raise ValueError("Require positive epochs/batch/patience/threads/lr and nonnegative min_delta/decay")
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if directory == output or directory.is_relative_to(output) or output.is_relative_to(directory):
        raise ValueError("Output must be separate from input data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    device = config["device"]
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(config["threads"], os.cpu_count() or 1))
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    check_split_games(directory)
    train, dev = [load_split(directory, split, kind) for split in ("train", "dev")]
    feature_count = train["home"].shape[-1]
    if feature_count != dev["home"].shape[-1]:
        raise ValueError("Train/dev feature widths differ")
    manifest = read(directory/"feature_manifest.json")
    preprocessing = read(directory/"preprocessing.json")
    names = manifest["feature_names"]
    if len(names) != feature_count or len(set(names)) != feature_count:
        raise ValueError("Feature manifest disagrees with tensors")
    model = MODELS[kind](feature_count=feature_count, **config["model_config"]).to(device)
    prior = float(train["target"].mean())
    if not 0 < prior < 1:
        raise ValueError("Training requires both outcome classes")
    with torch.no_grad():
        model.home_bias.fill_(float(np.log(prior/(1-prior))))
    optimizer = torch.optim.Adam([
        dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=config["weight_decay"]),
        dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)], lr=config["learning_rate"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {name: digest(directory/name) for name in
                  ("train.npz", "dev.npz", "train_audit.parquet", "dev_audit.parquet", "feature_manifest.json", "preprocessing.json")}
    write(output/"config.json", dict(config, model=kind, model_config=model.config, device_used=device,
        data_dir=str(directory), input_sha256=provenance, parameter_count=sum(p.numel() for p in model.parameters()),
        loss="equal-example BCE; duration is not a loss weight", analysis="retrospective_same_season_end",
        target=manifest["target"], accuracy_scope="non-tied examples; BCE includes every example",
        checkpoint_metric="dev_bce", test_used_during_training=False))
    best, patience_best, stale, rows = np.inf, np.inf, 0, []
    for epoch in range(config["epochs"]+1):
        if epoch:
            model.train()
            order = torch.randperm(len(train["target"]), generator=generator).numpy()
            for start in range(0, len(order), config["batch_size"]):
                *inputs, target = batch(train, order[start:start+config["batch_size"]], device, kind)
                optimizer.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(model(*inputs), target).backward()
                optimizer.step()
        row = dict(epoch=epoch)
        for split, data in (("train", train), ("dev", dev)):
            measured = metrics(predict_logits(model, data, kind, config["batch_size"]), data["target"])
            row.update({f"{split}_{k}": measured[k] for k in ("bce", "accuracy")})
        rows.append(row)
        value = row["dev_bce"]
        accuracy = f"{row['dev_accuracy']:.2%}" if row['dev_accuracy'] is not None else "n/a (all ties)"
        print(f"Epoch {epoch:03d} train BCE={row['train_bce']:.6f} dev BCE={value:.6f} dev accuracy={accuracy}", flush=True)
        if value < best:
            best = value
            torch.save(dict(model=kind, model_config=model.config, state_dict=model.state_dict(), epoch=epoch,
                train_prior=prior, feature_names=names, preprocessing=preprocessing,
                target=manifest["target"],
                checkpoint_metric="dev_bce"), output/"best.pt")
        if epoch == 0 or value < patience_best-config["min_delta"]:
            patience_best, stale = value, 0
        else:
            stale += 1
            if stale >= config["patience"]:
                break
    saved = torch.load(output/"best.pt", weights_only=True, map_location="cpu")
    selected = load_model(saved, device)
    result = dict(best_epoch=saved["epoch"], test_evaluated=False)
    for split, data in (("train", train), ("dev", dev)):
        baseline = np.full(len(data["target"]), np.log(prior/(1-prior)))
        result[split] = dict(model=metrics(predict_logits(selected, data, kind, config["batch_size"]), data["target"]),
                             constant_baseline=metrics(baseline, data["target"]))
    write(output/"metrics.json", result)
    with (output/"history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    loss_plot(rows, output/"loss.png", saved["epoch"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path)
    for key in ("epochs", "batch_size", "seed", "threads"):
        parser.add_argument("--"+key.replace("_", "-"), type=int)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"))
    args = parser.parse_args()
    config = read(args.config or ROOT/"models"/args.model/"config.json")
    for key in ("epochs", "batch_size", "seed", "threads", "device"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    run(args.model, args.data_dir or ROOT/"data/processed"/args.model,
        args.output_dir or ROOT/"models"/args.model/"outputs/run", config)


if __name__ == "__main__":
    main()
