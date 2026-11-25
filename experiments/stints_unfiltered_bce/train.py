"""Equal-stint BCE training, with ties and no score/clock context.

Only train/dev partitions are opened here. The sweep evaluates its chosen
configuration on test after writing the dev-only selection artifact.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .network import StintMLP

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(logits, target):
    """Stable soft-label BCE on every stint; accuracy only on decisive stints."""
    z, y = np.asarray(logits, np.float64), np.asarray(target, np.float64)
    if (z.ndim != 1 or z.shape != y.shape or not len(z)
            or not np.isfinite(z).all() or not np.isin(y, (0., .5, 1.)).all()):
        raise ValueError("Require finite aligned logits and win/tie/loss targets")
    decisive, ties = y != .5, y == .5
    probability = np.exp(-np.logaddexp(0., -z))
    return dict(examples=len(y), wins=int((y == 1).sum()), ties=int(ties.sum()),
                losses=int((y == 0).sum()), bce=float(np.mean(np.logaddexp(0., z) - y*z)),
                decisive_examples=int(decisive.sum()),
                decisive_accuracy=float(np.mean((z[decisive] > 0) == y[decisive])) if decisive.any() else None,
                tie_mean_prediction=float(probability[ties].mean()) if ties.any() else None,
                tie_bce=float(np.mean(np.logaddexp(0., z[ties]) - .5*z[ties])) if ties.any() else None)


def validate_config(config):
    for key in ("epochs", "batch_size", "patience", "threads"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "l2", "min_delta", "dropout"):
        if isinstance(config[key], bool) or not np.isfinite(config[key]):
            raise ValueError(f"{key} must be finite")
    if (config["learning_rate"] <= 0 or config["l2"] < 0 or config["min_delta"] < 0
            or not 0 <= config["dropout"] < 1 or config["device"] != "cpu"):
        raise ValueError("Invalid learning rate, L2, min_delta, dropout, or CPU device")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int) or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(config.get("balanced_batches", False), bool):
        raise ValueError("balanced_batches must be a boolean")
    interval = config.get("selection_interval", 1)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError("selection_interval must be a positive integer")


def load_profiles(directory):
    profiles = np.load(Path(directory) / "profiles.npy", allow_pickle=False)
    manifest = read_json(Path(directory) / "feature_manifest.json")
    state = read_json(Path(directory) / "preprocessing.json")
    names = manifest["feature_names"]
    if (profiles.dtype != np.float32 or profiles.ndim != 2 or not len(profiles)
            or profiles.shape[1] != 507 or len(names) != 507 or len(set(names)) != 507
            or state["feature_names"] != names or state["clip_percentiles"] != [3., 97.]
            or state.get("fixed_ranges", {})
            or not np.isfinite(profiles).all()):
        raise ValueError("Require finite 507-feature profiles with matching 3/97 preprocessing")
    if manifest.get("context_features", []):
        raise ValueError("This experiment has no context inputs")
    return profiles, manifest, state


def load_partition(directory, split, profile_count):
    if split not in ("train", "dev", "test"):
        raise ValueError("Unknown partition")
    with np.load(Path(directory) / f"{split}.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"home_indices", "away_indices", "target", "row_indices"}:
            raise ValueError(f"Unexpected {split} archive fields")
        data = {key: archive[key] for key in archive.files}
    n = len(data["target"])
    if (not n or data["target"].shape != (n,) or data["target"].dtype != np.float32
            or not np.isin(data["target"], (0., .5, 1.)).all()
            or data["row_indices"].shape != (n,) or data["row_indices"].dtype != np.int64
            or len(np.unique(data["row_indices"])) != n or np.any(data["row_indices"] < 0)):
        raise ValueError(f"Invalid {split} targets or row identities")
    for key in ("home_indices", "away_indices"):
        indices = data[key]
        if (indices.shape != (n, 5) or indices.dtype != np.int64 or np.any(indices < 0)
                or np.any(indices >= profile_count)):
            raise ValueError(f"Invalid {split} profile indices")
    return data


def ensure_disjoint(*partitions):
    rows = np.concatenate([p["row_indices"] for p in partitions])
    if len(np.unique(rows)) != len(rows):
        raise ValueError("A source stint occurs in multiple partitions")


def tensor_partition(data):
    return {key: torch.from_numpy(value) for key, value in data.items() if key != "row_indices"}


def minibatches(order, batch_size, balanced=False):
    """Partition a shuffled order exactly once, optionally balancing every batch.

    The default retains the original fixed-size chunks and smaller final batch.
    Balanced batches use ceil(N / batch_size) chunks whose sizes differ by at
    most one, preventing a small end-of-epoch batch without dropping examples.
    """
    if (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
            or not isinstance(balanced, bool)
            or not isinstance(order, (torch.Tensor, np.ndarray))
            or order.ndim != 1 or not len(order)):
        raise ValueError("Require a nonempty 1D order, positive batch size, and boolean balancing")
    if balanced:
        count = (len(order) + batch_size - 1) // batch_size
        return tuple(torch.tensor_split(order, count) if isinstance(order, torch.Tensor)
                     else np.array_split(order, count))
    return tuple(order[start:start + batch_size] for start in range(0, len(order), batch_size))


def batch_logits(model, profiles, data, indices):
    return model(profiles[data["home_indices"][indices]], profiles[data["away_indices"][indices]])


@torch.no_grad()
def predict_logits(model, profiles, data, batch_size=256):
    model.eval()
    output = [batch_logits(model, profiles, data, slice(i, i + batch_size)).numpy()
              for i in range(0, len(data["target"]), batch_size)]
    return np.concatenate(output)


def loss_plot(rows, destination, best_epoch, *, title="No-context stint MLP", selection_interval=1):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_unfiltered_bce_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for split in ("train", "dev"):
        ax.plot([r["epoch"] for r in rows], [r[f"{split}_bce"] for r in rows], label=split)
    label = f"Best {'eligible ' if selection_interval > 1 else ''}dev epoch {best_epoch}"
    ax.axvline(best_epoch, color=".5", linestyle="--", label=label)
    ax.set(xlabel="Epoch", ylabel="Equal-stint BCE", title=title)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def provenance(directory, include_test=False):
    names = ["profiles.npy", "feature_manifest.json", "preprocessing.json", "train.npz", "dev.npz"]
    if include_test:
        names.append("test.npz")
    return {name: digest(Path(directory) / name) for name in names}


def run(directory, output, config, *, resume=False, dataset=None, model_class=StintMLP):
    validate_config(config)
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if directory == output or directory.is_relative_to(output) or output.is_relative_to(directory):
        raise ValueError("Keep prepared data and run outputs separate")
    if output.exists() and any(output.iterdir()):
        if resume and (output / "metrics.json").exists():
            existing = read_json(output / "config.json")
            if existing["training"] != config or existing["input_sha256"] != provenance(directory):
                raise ValueError("Completed run differs from requested config or dataset")
            return read_json(output / "metrics.json")
        if not resume:
            raise ValueError(f"Use a fresh output directory or --resume: {output}")
        if (output / "config.json").exists() and read_json(output / "config.json")["training"] != config:
            raise ValueError("Interrupted run has a different configuration")
        print(f"Restarting incomplete run: {output.name}", flush=True)
    started = time.monotonic()
    torch.set_num_threads(min(config["threads"], os.cpu_count() or 1))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if dataset is None:
        values, manifest, state = load_profiles(directory)
        train = load_partition(directory, "train", len(values))
        dev = load_partition(directory, "dev", len(values))
        ensure_disjoint(train, dev)
        dataset = (torch.from_numpy(values), manifest, state, train, dev,
                   tensor_partition(train), tensor_partition(dev))
    profiles, manifest, state, train, dev, train_tensors, dev_tensors = dataset
    model = model_class(**config["model_config"], dropout=config["dropout"])
    prior = float(train["target"].mean())
    if not 0 < prior < 1:
        raise ValueError("Training expected outcome must lie strictly between 0 and 1")
    with torch.no_grad():
        model.home_bias.fill_(math.log(prior / (1-prior)))
    optimizer = torch.optim.Adam([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": config["l2"]},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.}],
        lr=config["learning_rate"])
    generator = torch.Generator().manual_seed(config["seed"])
    selection_interval = config.get("selection_interval", 1)
    output.mkdir(parents=True, exist_ok=True)
    source_hashes = provenance(directory)
    write_json(output / "config.json", dict(training=config, data_dir=str(directory),
        input_sha256=source_hashes, parameter_count=sum(p.numel() for p in model.parameters()),
        loss="equal-stint BCEWithLogitsLoss; targets loss=0,tie=0.5,win=1", context_features=[],
        optimizer="Adam with coupled L2 on weight matrices only", checkpoint_metric="dev_bce",
        checkpoint_selection_interval=selection_interval,
        checkpoint_selection=f"Lowest dev BCE at epoch zero, every {selection_interval} epochs, or the final epoch",
        test_used_during_training=False, torch_version=str(torch.__version__)))
    best, patience_best, stale, rows, optimizer_steps = math.inf, math.inf, 0, [], 0
    with (output / "history.csv").open("w", newline="") as stream:
        writer = None
        for epoch in range(config["epochs"] + 1):
            epoch_start = time.monotonic()
            if epoch:
                model.train()
                order = torch.randperm(len(train["target"]), generator=generator)
                for indices in minibatches(order, config["batch_size"], config.get("balanced_batches", False)):
                    optimizer.zero_grad(set_to_none=True)
                    logits = batch_logits(model, profiles, train_tensors, indices)
                    loss = F.binary_cross_entropy_with_logits(logits, train_tensors["target"][indices])
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training BCE")
                    loss.backward()
                    optimizer.step()
                    optimizer_steps += 1
            eligible = epoch == 0 or epoch % selection_interval == 0 or epoch == config["epochs"]
            row = {"epoch": epoch, "optimizer_steps": optimizer_steps, "checkpoint_eligible": eligible}
            for name, raw, tensors in (("train", train, train_tensors), ("dev", dev, dev_tensors)):
                logits = predict_logits(model, profiles, tensors, config["batch_size"])
                score = metrics(logits, raw["target"])
                row.update({f"{name}_{key}": score[key] for key in ("bce", "decisive_accuracy", "tie_bce")})
                values = np.asarray(logits, dtype=np.float64)
                row.update({f"{name}_logit_mean": float(values.mean()),
                            f"{name}_logit_std": float(values.std()),
                            f"{name}_mean_prediction": float(np.exp(-np.logaddexp(0., -values)).mean())})
            matrix_norm_squared = sum(p.detach().square().sum() for p in model.parameters() if p.ndim >= 2)
            row["train_l2_penalty"] = float(.5 * config["l2"] * matrix_norm_squared)
            row["train_objective"] = row["train_bce"] + row["train_l2_penalty"]
            row["epoch_seconds"] = time.monotonic() - epoch_start
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            value = row["dev_bce"]
            print(f"epoch={epoch:03d} train_bce={row['train_bce']:.6f} dev_bce={value:.6f} "
                  f"seconds={row['epoch_seconds']:.2f}", flush=True)
            if eligible and value < best:
                best = value
                checkpoint = dict(model_config=model.config, state_dict=model.state_dict(), epoch=epoch,
                    train_prior=prior, feature_names=manifest["feature_names"], preprocessing=state,
                    training=config, input_sha256=source_hashes, checkpoint_metric="dev_bce",
                    optimizer_steps=optimizer_steps)
                torch.save(checkpoint, output / "best.pt.tmp")
                (output / "best.pt.tmp").replace(output / "best.pt")
            if not eligible:
                continue
            if epoch == 0 or value < patience_best - config["min_delta"]:
                patience_best, stale = value, 0
            else:
                stale += 1
                if stale >= config["patience"]:
                    break
    saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state_dict"])
    result = dict(best_epoch=saved["epoch"], last_epoch=rows[-1]["epoch"], test_evaluated=False,
                  optimizer_steps=optimizer_steps, final_optimizer_steps=optimizer_steps,
                  best_optimizer_steps=saved["optimizer_steps"])
    baseline_logit = math.log(prior / (1-prior))
    for name, raw, tensors in (("train", train, train_tensors), ("dev", dev, dev_tensors)):
        result[name] = dict(model=metrics(predict_logits(model, profiles, tensors, config["batch_size"]), raw["target"]),
                            constant_baseline=metrics(np.full(len(raw["target"]), baseline_logit), raw["target"]))
    pooling = config["model_config"].get("pooling")
    title = (f"No-context attention + {'PMA' if pooling == 'pma' else 'mean pooling'}"
             if pooling is not None else "No-context stint MLP")
    title = config.get("plot_title", title)
    loss_plot(rows, output / "loss.png", saved["epoch"], title=title, selection_interval=selection_interval)
    result["elapsed_seconds"] = time.monotonic() - started
    write_json(output / "metrics.json", result)
    return result


def evaluate_test(directory, run_dir, *, model_class=StintMLP):
    """Called only after sweep selection has been frozen using dev metrics."""
    directory, run_dir = Path(directory), Path(run_dir)
    saved = torch.load(run_dir / "best.pt", weights_only=True, map_location="cpu")
    values, manifest, state = load_profiles(directory)
    if (manifest["feature_names"] != saved["feature_names"] or state != saved["preprocessing"]
            or provenance(directory) != saved["input_sha256"]):
        raise ValueError("Checkpoint and evaluation preprocessing/data differ")
    train = load_partition(directory, "train", len(values))
    dev = load_partition(directory, "dev", len(values))
    test = load_partition(directory, "test", len(values))
    ensure_disjoint(train, dev, test)
    model = model_class(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    logits = predict_logits(model, torch.from_numpy(values), tensor_partition(test), saved["training"]["batch_size"])
    prior = saved["train_prior"]
    result = dict(split="test", checkpoint_epoch=saved["epoch"], input_sha256=provenance(directory, True),
        model=metrics(logits, test["target"]),
        constant_baseline=metrics(np.full(len(logits), math.log(prior/(1-prior))), test["target"]))
    write_json(run_dir / "test_metrics.json", result)
    np.savez_compressed(run_dir / "test_predictions.npz", row_indices=test["row_indices"],
                        target=test["target"], logit=logits,
                        expected_outcome=np.exp(-np.logaddexp(0., -logits)))
    return result
