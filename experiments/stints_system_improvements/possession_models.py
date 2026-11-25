"""Fit scoring rates on the same reconstructed possessions with two exposures."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR, StintSplit, check_audit_split_separation, load_split
from experiments.stints_ridge_pairs.run import DURATION_GROUPS

from .types import DEFAULT_OUTPUT, load_pre_stint_context


LABELS = {
    "clock_linear": "Minutes + linear",
    "possessions_linear": "Possessions + linear",
    "possessions_mlp": "Possessions + MLP",
}


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    epochs: int = 24
    patience: int = 5
    batch_size: int = 2024
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    threads: int = 4


class RateScorer(nn.Module):
    """Share one rate model across offenses and defenses and both team orders."""

    def __init__(self, nonlinear: bool, base_rate: Tensor):
        super().__init__()
        if nonlinear:
            self.encoder = nn.Sequential(nn.Linear(507, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
            self.scorer = nn.Sequential(nn.Linear(39, 32), nn.GELU(), nn.Linear(32, 1))
            output = self.scorer[-1]
        else:
            self.encoder = nn.Identity()
            self.scorer = nn.Linear(1021, 1)
            output = self.scorer
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.register_buffer("base_log_rate", base_rate.clamp_min(1e-5).log())
        self.register_buffer("away_context_sign", torch.tensor([-1., 1., 1., 1., -1., -1.]))

    def forward(self, profiles: Tensor, home: Tensor, away: Tensor, context: Tensor):
        indices, lookup = torch.unique(torch.cat((home, away), dim=1), return_inverse=True)
        lineups = self.encoder(profiles[indices])[lookup]
        home_summary = lineups[:, :5].mean(dim=1)
        away_summary = lineups[:, 5:].mean(dim=1)
        home_state = torch.cat((context, torch.ones_like(context[:, :1])), dim=-1)
        away_state = torch.cat((context * self.away_context_sign, torch.zeros_like(context[:, :1])), dim=-1)
        inputs = torch.stack((
            torch.cat((home_summary, away_summary, home_state), dim=-1),
            torch.cat((away_summary, home_summary, away_state), dim=-1),
        ), dim=1)
        return (self.scorer(inputs).squeeze(-1) + self.base_log_rate).clamp(-8.0, 5.0)


class PossessionSplit(NamedTuple):
    source: StintSplit
    rows: np.ndarray
    profiles: Tensor
    home: Tensor
    away: Tensor
    context: Tensor
    minutes: Tensor
    counts: Tensor
    points: Tensor

    def exposure(self, arm):
        return self.minutes[:, None].expand_as(self.counts) if arm == "clock_linear" else self.counts

    def log_rates(self, model, rows):
        return model(self.profiles, self.home[rows], self.away[rows], self.context[rows])


def read_reconstruction(data_dir, cache, split):
    source = load_split(data_dir, split)
    with np.load(cache / f"{split}.npz", allow_pickle=False) as archive:
        for column in ("game_ids", "stint_ids"):
            if not np.array_equal(archive[column], getattr(source, column)):
                raise ValueError(f"{split}: reconstructed {column} do not match prepared stint order")
        counts = np.column_stack((archive["home_possessions"], archive["away_possessions"]))
        points = np.column_stack((archive["home_possession_points"], archive["away_possession_points"]))
    for values in (counts, points):
        if (values.shape != (len(source), 2) or not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values != np.floor(values))):
            raise ValueError(f"{split}: expected nonnegative integer per-team counts and points")
    if np.any((counts == 0) & (points != 0)):
        raise ValueError(f"{split}: points with zero accepted possessions")
    rows = np.flatnonzero(counts.sum(axis=1))
    if not len(rows):
        raise ValueError(f"{split}: no stints with accepted possessions")
    context = load_pre_stint_context(data_dir, source)
    return PossessionSplit(
        source, rows, torch.from_numpy(source.profiles), torch.from_numpy(source.home_index[rows]),
        torch.from_numpy(source.away_index[rows]), torch.from_numpy(context[rows]),
        torch.from_numpy(source.minutes[rows]), torch.from_numpy(counts[rows].astype(np.float32)),
        torch.from_numpy(points[rows].astype(np.float32)),
    )


def poisson_nll(log_rate, exposure, points):
    log_expected = log_rate + exposure.clamp_min(torch.finfo(exposure.dtype).tiny).log()
    return exposure * log_rate.exp() - points * log_expected + torch.lgamma(points + 1)


@torch.inference_mode()
def inference(model, split, arm, batch_size):
    model.eval()
    log_rates = torch.cat([
        split.log_rates(model, slice(lo, lo + batch_size))
        for lo in range(0, len(split.rows), batch_size)
    ])
    exposure = split.exposure(arm)
    return log_rates.exp() * exposure, poisson_nll(log_rates, exposure, split.points)


def fit(arm, train, dev, settings, output):
    torch.manual_seed(settings.seed)
    shuffle = torch.Generator().manual_seed(settings.seed)
    exposure = train.exposure(arm)
    totals = exposure.sum(dim=0)
    if not torch.all(totals > 0):
        raise ValueError("Training data must contain positive scoring exposure for both teams")
    model = RateScorer(arm == "possessions_mlp", train.points.sum(dim=0) / totals)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    initial_dev = inference(model, dev, arm, settings.batch_size)[1].mean().item()
    history = [dict(epoch=0, dev_nll=initial_dev)]
    best, best_epoch = initial_dev, 0
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    for epoch in range(1, settings.epochs + 1):
        started = monotonic()
        model.train()
        total = 0.0
        for rows in torch.randperm(len(train.rows), generator=shuffle).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            log_rates = train.log_rates(model, rows)
            loss = poisson_nll(log_rates, exposure[rows], train.points[rows]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        dev_nll = inference(model, dev, arm, settings.batch_size)[1].mean().item()
        history.append(dict(epoch=epoch, train_nll=total / len(train.rows), dev_nll=dev_nll))
        if dev_nll < best:
            best, best_epoch = dev_nll, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"{arm} epoch {epoch}  train {history[-1]['train_nll']:.6f}  "
              f"dev {dev_nll:.6f}  ({monotonic() - started:.1f}s)", flush=True)
        if epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, arm=arm, epoch=best_epoch), output / f"{arm}.pt")
    return model, best_epoch, history


def evaluate(split, prediction, losses):
    pred_margin = prediction[:, 0] - prediction[:, 1]
    actual_margin = split.points[:, 0] - split.points[:, 1]
    error = pred_margin - actual_margin
    seconds = split.source.duration_seconds[split.rows]
    groups = {"All durations": np.ones(len(seconds), dtype=bool)}
    groups.update({label: (seconds >= lo) & (seconds < hi) for label, lo, hi in DURATION_GROUPS})
    metrics = {}
    for label, use in groups.items():
        if not use.any():
            continue
        decided = use & (actual_margin.numpy() != 0)
        metrics[label] = dict(
            stints=int(use.sum()), possessions=int(split.counts[use].sum()), non_ties=int(decided.sum()),
            nll=losses[use].mean().item(), margin_mae=error[use].abs().mean().item(),
            margin_rmse=error[use].square().mean().sqrt().item(),
            home_mae=(prediction[use, 0] - split.points[use, 0]).abs().mean().item(),
            away_mae=(prediction[use, 1] - split.points[use, 1]).abs().mean().item(),
            accuracy=(pred_margin[decided].sign() == actual_margin[decided].sign()).float().mean().item()
            if decided.any() else None,
        )
    return metrics


def coverage(split):
    return dict(
        source_stints=len(split.source), stints_with_possessions=len(split.rows),
        games_with_possessions=len(np.unique(split.source.game_ids[split.rows])),
        home_possessions=int(split.counts[:, 0].sum()), away_possessions=int(split.counts[:, 1].sum()),
        home_points=int(split.points[:, 0].sum()), away_points=int(split.points[:, 1].sum()),
    )


def paired_intervals(split, predictions, losses, seed):
    _, game = np.unique(split.source.game_ids[split.rows], return_inverse=True)
    games = game.max() + 1
    if games < 2:
        return {}
    draws = np.random.default_rng(seed).integers(games, size=(2000, games))
    sample_sizes = np.bincount(game)[draws].sum(axis=1)
    actual = split.points.numpy() @ np.array([1, -1])
    errors = {arm: np.abs(prediction @ np.array([1, -1]) - actual) for arm, prediction in predictions.items()}
    pairs = (("possessions_linear", "clock_linear"), ("possessions_mlp", "possessions_linear"))
    results = {}
    for model, baseline in pairs:
        differences = {
            "poisson_nll": losses[model].mean(axis=1) - losses[baseline].mean(axis=1),
            "margin_mae": errors[model] - errors[baseline],
        }
        results[f"{model}_vs_{baseline}"] = {
            name: np.quantile(
                np.bincount(game, weights=delta)[draws].sum(axis=1) / sample_sizes, [.025, .975],
            ).tolist()
            for name, delta in differences.items()
        }
    return results


def plot_loss(output, histories):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for split, ax in zip(("train", "dev"), axes):
        for arm, history in histories.items():
            points = [(row["epoch"], row[f"{split}_nll"]) for row in history if f"{split}_nll" in row]
            epochs, values = zip(*points)
            ax.plot(epochs, values, marker=".", label=LABELS[arm])
        ax.set(xlabel="Epoch", ylabel="Poisson loss", title="Training stints" if split == "train" else "Development stints")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "loss.png", dpi=160)
    plt.close(fig)


def report(output, result):
    rows = [
        "# Scoring reconstructed possessions",
        "",
        "Both sides' lineups and the known starting game state predict scoring rates.",
        "Every comparison uses the exact same points from accepted possessions.",
        "Actual counts condition the possession models during retrospective evaluation.",
        "",
        "| Split | Stints with possessions / source stints | Accepted possessions |",
        "|---|---:|---:|",
    ]
    for name, count in result["coverage"].items():
        total = count["home_possessions"] + count["away_possessions"]
        rows.append(f"| {name} | {count['stints_with_possessions']:,} / {count['source_stints']:,} | {total:,} |")
    rows += [
        "", "| Model | Epoch | Dev Poisson NLL | Test Poisson NLL | Test margin MAE | Test sign accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, label in LABELS.items():
        dev = result["metrics"][arm]["dev"]["All durations"]
        test = result["metrics"][arm]["test"]["All durations"]
        accuracy = "—" if test["accuracy"] is None else f"{100 * test['accuracy']:.2f}%"
        rows.append(f"| {label} | {result['best_epochs'][arm]} | {dev['nll']:.5f} | {test['nll']:.5f} | "
                    f"{test['margin_mae']:.3f} | {accuracy} |")
    rows += [
        "", "Poisson loss is averaged over team-scoring totals per stint. Accuracy uses non-tied margins "
        "from reconstructed possessions. The minutes model uses these same labels and realized stint minutes.",
        "", "## Differences on the same test games", "",
        "The 95% intervals come from resampling whole games. Negative values favor the first model.", "",
        "| Comparison | Poisson loss | Margin MAE |", "|---|---:|---:|",
    ]
    for name, intervals in result["paired_test_intervals"].items():
        first, second = name.split("_vs_")
        values = ["[" + ", ".join(f"{bound:+.4f}" for bound in limits) + "]" for limits in intervals.values()]
        rows.append(f"| {LABELS[first]} vs. {LABELS[second]} | " + " | ".join(values) + " |")
    rows += ["", "![Training and development losses](loss.png)", ""]
    (output / "RESULTS.md").write_text("\n".join(rows))


def run(data_dir, cache, output, settings):
    if min(settings.epochs, settings.patience, settings.batch_size, settings.threads) < 1:
        raise ValueError("Training sizes and counts must be positive")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings.threads)
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    splits = {name: read_reconstruction(data_dir, cache, name) for name in ("train", "dev")}
    for name, split in splits.items():
        print(name, coverage(split), flush=True)
    models, epochs, histories = {}, {}, {}
    for arm in LABELS:
        models[arm], epochs[arm], histories[arm] = fit(arm, splits["train"], splits["dev"], settings, output)

    check_audit_split_separation(data_dir)
    splits["test"] = read_reconstruction(data_dir, cache, "test")
    results = {arm: {} for arm in LABELS}
    for name in ("dev", "test"):
        split = splits[name]
        predictions, saved_losses = {}, {}
        for arm, model in models.items():
            predicted, losses = inference(model, split, arm, settings.batch_size)
            predictions[arm] = predicted.numpy()
            saved_losses[arm] = losses.numpy()
            results[arm][name] = evaluate(split, predicted, losses)
        np.savez_compressed(
            output / f"{name}_predictions.npz", **predictions, stint_rows=split.rows,
            game_ids=split.source.game_ids[split.rows].astype(str), stint_ids=split.source.stint_ids[split.rows].astype(str),
            points=split.points.numpy(), possessions=split.counts.numpy(), duration_seconds=split.source.duration_seconds[split.rows],
        )
    result = dict(
        data_dir=str(data_dir.resolve()), reconstruction_dir=str(cache.resolve()), settings=asdict(settings),
        coverage={name: coverage(split) for name, split in splits.items()},
        best_epochs=epochs, histories=histories, metrics=results,
        paired_test_intervals=paired_intervals(splits["test"], predictions, saved_losses, settings.seed),
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    report(output, result)
    plot_loss(output, histories)
    print(f"Results written to {output}", flush=True)
    return result


def main():
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_OUTPUT / "possession_data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = vars(parser.parse_args())
    run(args.pop("data_dir"), args.pop("cache"), args.pop("output_dir"), Settings(**args))


if __name__ == "__main__":
    main()
