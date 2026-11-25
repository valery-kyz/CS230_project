"""Compare duration-aware ridge and two pairwise margin models on the same stints."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch

from .data import DEFAULT_DATA_DIR, StintSplit, check_audit_split_separation, load_feature_manifest, load_split
from .model import StintPairModel, duration_huber_loss
from .ridge import crossfit_ridge, mean_feature_difference, select_ridge


@dataclass(frozen=True)
class Settings:
    min_stint_seconds: float = 0.0
    batch_size: int = 2024
    epochs: int = 20
    patience: int = 5
    seed: int = 42
    threads: int = 4
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    ridge_folds: int = 5


ARMS = {"equal_pairs": False, "attention_pairs": True}
LABELS = {"ridge": "Ridge", "equal_pairs": "Equal-weight pairs",
          "attention_pairs": "Attention-weighted opponent pairs"}
DURATION_GROUPS = (("Under 20 s", 0, 20), ("20 to under 60 s", 20, 60),
                   ("60 to under 120 s", 60, 120), ("120 s and up", 120, np.inf))


class TensorSplit(NamedTuple):
    profiles: torch.Tensor
    home: torch.Tensor
    away: torch.Tensor
    minutes: torch.Tensor
    margin: torch.Tensor
    ridge_rate: torch.Tensor

    def predict(self, model, rows):
        return model.forward_profiles(
            self.profiles, self.home[rows], self.away[rows],
            self.minutes[rows], self.ridge_rate[rows],
        )


def as_tensors(split: StintSplit, ridge_rate: np.ndarray) -> TensorSplit:
    return TensorSplit(*(torch.from_numpy(value) for value in (
        split.profiles, split.home_index, split.away_index, split.minutes,
        split.margin, np.asarray(ridge_rate, dtype=np.float32),
    )))


def design_matrix(split: StintSplit) -> np.ndarray:
    """Build only one 507-feature ridge row per stint."""
    design = np.empty((len(split), split.profiles.shape[1]), dtype=np.float32)
    for lo in range(0, len(split), 2048):
        rows = slice(lo, lo + 2048)
        design[rows] = mean_feature_difference(
            split.profiles[split.home_index[rows]], split.profiles[split.away_index[rows]],
        )
    return design


@torch.inference_mode()
def predict(model: StintPairModel, split: TensorSplit, batch_size: int) -> np.ndarray:
    model.eval()
    margin = torch.cat([
        split.predict(model, slice(lo, lo + batch_size))
        for lo in range(0, len(split.margin), batch_size)
    ])
    if not torch.isfinite(margin).all():
        raise ValueError("Nonfinite predicted margin")
    return margin.numpy()


def loss_values(prediction, margin, minutes) -> np.ndarray:
    return duration_huber_loss(
        torch.from_numpy(prediction), torch.from_numpy(margin), torch.from_numpy(minutes),
        reduction="none",
    ).numpy()


def fit_pair(name, train, dev, settings, output, *, model_factory=None, grouped_rows=None):
    # Shared seeds and minibatch orders give a matched comparison.
    torch.manual_seed(settings.seed)
    shuffle = torch.Generator().manual_seed(settings.seed)
    model = StintPairModel(attention=ARMS[name]) if model_factory is None else model_factory()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay,
    )
    train_initial = (train.minutes * train.ridge_rate).numpy()
    dev_initial = (dev.minutes * dev.ridge_rate).numpy()
    history = [dict(
        epoch=0,
        train_loss=float(loss_values(train_initial, train.margin.numpy(), train.minutes.numpy()).mean()),
        dev_loss=float(loss_values(dev_initial, dev.margin.numpy(), dev.minutes.numpy()).mean()),
    )]
    best_epoch, best, best_state = 0, float("inf"), None
    for epoch in range(1, settings.epochs + 1):
        started = monotonic()
        model.train()
        total = 0.0
        if grouped_rows is None:
            order = torch.randperm(len(train.margin), generator=shuffle)
        else:
            game_order = torch.randperm(len(grouped_rows), generator=shuffle).tolist()
            order = torch.cat([grouped_rows[index] for index in game_order])
        if grouped_rows is None:
            batches = order.split(settings.batch_size)
        else:
            batch_count = (len(order) + settings.batch_size - 1) // settings.batch_size
            batches = order.tensor_split(batch_count)
        for step, rows in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = duration_huber_loss(train.predict(model, rows), train.margin[rows], train.minutes[rows])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
            if grouped_rows is not None and step % max(1, len(batches) // 4) == 0:
                print(f"{name} epoch {epoch:2d}  batch {step}/{len(batches)}  "
                      f"({monotonic() - started:.1f}s)", flush=True)
        dev_pred = predict(model, dev, settings.batch_size)
        dev_loss = float(loss_values(dev_pred, dev.margin.numpy(), dev.minutes.numpy()).mean())
        record = dict(epoch=epoch, train_loss=total / len(order), dev_loss=dev_loss)
        history.append(record)
        if dev_loss < best:
            best_epoch, best = epoch, dev_loss
            best_state = {key: weight.detach().clone() for key, weight in model.state_dict().items()}
            checkpoint = {"state_dict": best_state, "epoch": best_epoch}
            if model_factory is None:
                checkpoint["attention"] = ARMS[name]
            else:
                checkpoint["arm"] = name
            checkpoint_path = output / f"{name}.pt"
            pending_path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, pending_path)
            pending_path.replace(checkpoint_path)
        print(f"{name} epoch {epoch:2d}  train {record['train_loss']:.6f}  "
              f"dev {dev_loss:.6f}  ({monotonic() - started:.1f}s)", flush=True)
        if epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, history


def evaluate(split: StintSplit, predictions, ridge_prediction):
    seconds = split.duration_seconds
    groups = {"All durations": np.ones(len(split), dtype=bool)}
    groups.update({label: (seconds >= lo) & (seconds < hi) for label, lo, hi in DURATION_GROUPS})
    losses = loss_values(predictions, split.margin, split.minutes)
    error = predictions - split.margin
    results = {}
    for label, use in groups.items():
        if not use.any():
            continue
        non_tie = use & (split.margin != 0)
        results[label] = dict(
            stints=int(use.sum()),
            non_ties=int(non_tie.sum()),
            loss=float(losses[use].mean()),
            mae=float(np.abs(error[use]).mean()),
            rmse=float(np.sqrt(np.mean(np.square(error[use])))),
            accuracy=float(np.mean(np.sign(predictions[non_tie]) == np.sign(split.margin[non_tie])))
            if non_tie.any() else None,
            mean_absolute_change_from_ridge=float(np.abs(predictions[use] - ridge_prediction[use]).mean()),
        )
    return results


def paired_intervals(split, predictions, seed):
    """Resample whole test games to account for correlated stints."""
    games, group = np.unique(split.game_ids, return_inverse=True)
    n = len(games)
    if n < 2:
        return {}
    random = np.random.default_rng(seed)
    draws = random.integers(n, size=(2000, n))
    non_tie = split.margin != 0
    rows_per_game = np.bincount(group)[draws].sum(axis=1)
    decided_per_game = np.bincount(group, weights=non_tie)[draws].sum(axis=1)
    actual_sign = np.sign(split.margin)
    results = {}
    arms = [name for name in predictions if name != "ridge"]
    comparisons = [(arm, "ridge") for arm in arms]
    comparisons.extend((arm, arms[0]) for arm in arms[1:])
    for current, reference in comparisons:
        left, right = predictions[current], predictions[reference]
        delta_mae = np.abs(left - split.margin) - np.abs(right - split.margin)
        delta_huber = loss_values(left, split.margin, split.minutes) - loss_values(right, split.margin, split.minutes)
        delta_correct = (np.sign(left) == actual_sign).astype(float) - (np.sign(right) == actual_sign)
        total_mae = np.bincount(group, weights=delta_mae)[draws].sum(axis=1)
        total_huber = np.bincount(group, weights=delta_huber)[draws].sum(axis=1)
        total_correct = np.bincount(group, weights=delta_correct * non_tie)[draws].sum(axis=1)
        decided = decided_per_game > 0
        results[f"{current}_vs_{reference}"] = {
            "huber_delta_95pct": np.quantile(total_huber / rows_per_game, [.025, .975]).tolist(),
            "mae_delta_95pct": np.quantile(total_mae / rows_per_game, [.025, .975]).tolist(),
            "accuracy_delta_95pct": (
                np.quantile(total_correct[decided] / decided_per_game[decided], [.025, .975]).tolist()
                if decided.any() else None
            ),
        }
    return results


def plot_history(output, histories, labels=LABELS):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True, layout="constrained")
    for split, ax in zip(("train", "dev"), axes):
        reference = next(iter(histories.values()))[0][f"{split}_loss"]
        ax.axhline(reference, color="0.5", linestyle="--", label="Ridge")
        for name, history in histories.items():
            ax.plot([row["epoch"] for row in history], [row[f"{split}_loss"] for row in history],
                    marker=".", label=labels[name])
        ax.set_title("Training batches" if split == "train" else "Development games")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Duration-aware Huber loss")
    axes[1].legend(fontsize=7)
    fig.savefig(output / "loss.png", dpi=160)
    plt.close(fig)


def write_report(output, result, labels=LABELS, title="Stint margin with ridge and player pairs"):
    def accuracy(value):
        return f"{100 * value:.2f}%" if value is not None else "N/A"

    lines = [f"# {title}", "",
             "The models use the same chronological partitions, with entire games held out.",
             "The player inputs are 507 same-season final statistics. Duration is the realized stint length.", "",
             "| Split | Stints | Games | Date range |", "|---|---:|---:|---|"]
    for name, split in result["splits"].items():
        lines.append(f"| {name} | {split['stints']:,} | {split['games']:,} | "
                     f"{split['first_date']} to {split['last_date']} |")
    lines += ["", "## Overall comparison", "",
              "| Model | Selected epoch | Dev Huber | Test Huber | Test MAE | Test RMSE | Test winner accuracy |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in labels.items():
        dev = result["metrics"][name]["dev"]["All durations"]
        test = result["metrics"][name]["test"]["All durations"]
        epoch = result["best_epochs"].get(name, "—")
        lines.append(f"| {label} | {epoch} | {dev['loss']:.5f} | {test['loss']:.5f} | "
                     f"{test['mae']:.3f} | {test['rmse']:.3f} | {accuracy(test['accuracy'])} |")
    lines += ["", "Winner accuracy compares the signs of predicted and actual margins on non-tied stints.",
              "Epoch zero is the frozen ridge prediction. Each pair model uses its best trained epoch on the "
              "development set.", "", "## Test results by duration", "",
              "| Duration | Stints | Non-ties | " + " | ".join(
                  f"{label} MAE / accuracy" for label in labels.values()
              ) + " |", "|---|---:|---:|" + "---:|" * len(labels)]
    for label, _, _ in DURATION_GROUPS:
        if label not in result["metrics"]["ridge"]["test"]:
            continue
        row = [result["metrics"][name]["test"][label] for name in labels]
        entries = " | ".join(f"{m['mae']:.3f} / {accuracy(m['accuracy'])}" for m in row)
        lines.append(f"| {label} | {row[0]['stints']:,} | {row[0]['non_ties']:,} | {entries} |")
    lines += ["", "## Differences on the same test games", "",
              "Intervals are 95% paired bootstrap intervals with whole games resampled.",
              "Lower Huber and MAE and higher accuracy favor the first model.", "",
              "| Comparison | Huber difference interval | MAE difference interval, points | "
              "Accuracy difference interval, percentage points |",
              "|---|---:|---:|---:|"]
    for key, intervals in result["paired_test_intervals"].items():
        left, right = key.split("_vs_")
        huber_range = intervals.get("huber_delta_95pct")
        huber = "[" + ", ".join(f"{v:+.4f}" for v in huber_range) + "]" if huber_range else "N/A"
        mae = ", ".join(f"{v:+.4f}" for v in intervals["mae_delta_95pct"])
        acc_range = intervals["accuracy_delta_95pct"]
        acc = ", ".join(f"{100 * v:+.2f}" for v in acc_range) if acc_range else "N/A"
        lines.append(f"| {labels[left]} vs. {labels[right]} | {huber} | [{mae}] | [{acc}] |")
    lines += ["", "![Training and development losses](loss.png)", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def run(data_dir: Path, output: Path, settings: Settings, *, model_factories=None, labels=LABELS,
        title="Stint margin with ridge and player pairs", group_training_games=False):
    if (min(settings.batch_size, settings.epochs, settings.patience, settings.threads) < 1
            or settings.ridge_folds < 3
            or not np.isfinite(settings.min_stint_seconds) or settings.min_stint_seconds < 0):
        raise ValueError("Training sizes and counts must be positive, with at least three ridge folds "
                         "and a nonnegative duration cutoff")
    data_dir, output = data_dir.resolve(), output.resolve()
    if output.is_relative_to(data_dir):
        raise ValueError("Keep the experiment output separate from prepared data")
    manifest = load_feature_manifest(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings.threads)
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    splits = {}
    for name in ("train", "dev"):
        print(f"Reading {name} data", flush=True)
        splits[name] = load_split(data_dir, name, min_stint_seconds=settings.min_stint_seconds)
        print(f"  {len(splits[name]):,} stints", flush=True)
    train, dev = splits["train"], splits["dev"]
    train_design, dev_design = design_matrix(train), design_matrix(dev)
    print("Fitting ridge and game-held-out training offsets", flush=True)
    ridge, search = select_ridge(train_design, train.margin, train.minutes,
                                 dev_design, dev.margin, dev.minutes)
    oof, fold_indices, penalties = crossfit_ridge(
        train_design, train.margin, train.minutes, train.game_ids, seed=settings.seed,
        folds=settings.ridge_folds,
    )
    rates = {"train": oof, "dev": ridge.predict_rate(dev_design).astype(np.float32)}
    del train_design, dev_design
    np.savez_compressed(output / "ridge.npz", coefficients=ridge.coef, intercept=ridge.intercept,
                        feature_names=np.asarray(manifest["feature_names"]), penalty=ridge.penalty,
                        oof_rate=oof, oof_fold=fold_indices, train_game_ids=train.game_ids.astype(str),
                        train_stint_ids=train.stint_ids.astype(str))
    print(f"Ridge penalty {ridge.penalty:g}  dev loss {search[ridge.penalty]:.6f}", flush=True)
    train_t, dev_t = as_tensors(train, rates["train"]), as_tensors(dev, rates["dev"])
    models, epochs, histories = {}, {}, {}
    grouped_rows = None
    if group_training_games:
        _, game_index = np.unique(train.game_ids, return_inverse=True)
        ordered_rows = torch.from_numpy(np.argsort(game_index, kind="stable"))
        grouped_rows = ordered_rows.split(np.bincount(game_index).tolist())
    factories = dict.fromkeys(ARMS) if model_factories is None else model_factories
    for name, factory in factories.items():
        models[name], epochs[name], histories[name] = fit_pair(
            name, train_t, dev_t, settings, output, model_factory=factory, grouped_rows=grouped_rows,
        )
    del train_t, dev_t

    # The later games enter only after the ridge and all neural checkpoints are fixed.
    print("Evaluating the selected models on held-out test games", flush=True)
    check_audit_split_separation(data_dir)
    test = splits["test"] = load_split(data_dir, "test", min_stint_seconds=settings.min_stint_seconds)
    rates["test"] = ridge.predict_rate(design_matrix(test)).astype(np.float32)
    metrics = {name: {} for name in labels}
    for split_name in ("dev", "test"):
        split = splits[split_name]
        split_t = as_tensors(split, rates[split_name])
        baseline = split.minutes * rates[split_name]
        predictions = {"ridge": baseline}
        predictions.update({name: predict(model, split_t, settings.batch_size) for name, model in models.items()})
        for name, values in predictions.items():
            metrics[name][split_name] = evaluate(split, values, baseline)
        np.savez_compressed(output / f"{split_name}_predictions.npz", **predictions,
                            game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str),
                            margin=split.margin, duration_seconds=split.duration_seconds)
    result = dict(
        data_dir=str(data_dir),
        feature_timing=manifest.get("feature_timing"),
        group_training_games=group_training_games,
        settings=asdict(settings),
        ridge_penalty=ridge.penalty,
        ridge_penalty_dev_losses=search,
        ridge_crossfit_penalties=penalties,
        best_epochs=epochs,
        histories=histories,
        splits={key: dict(stints=len(value), games=len(np.unique(value.game_ids)),
                          first_date=str(value.dates.min())[:10], last_date=str(value.dates.max())[:10])
                for key, value in splits.items()},
        metrics=metrics,
        paired_test_intervals=paired_intervals(test, predictions, settings.seed),
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_history(output, histories, labels)
    write_report(output, result, labels, title)
    print(f"Results written to {output}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    defaults = Settings()
    parser.add_argument("--min-stint-seconds", type=float, default=defaults.min_stint_seconds)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = vars(parser.parse_args())
    run(args.pop("data_dir"), args.pop("output_dir"), Settings(**args))


if __name__ == "__main__":
    main()
