"""Predict accepted possession counts before applying frozen points-per-possession rates."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR, check_audit_split_separation

from .possession_models import (
    RateScorer,
    Settings,
    coverage,
    evaluate,
    fit,
    plot_loss,
    poisson_nll,
    read_reconstruction,
)
from .types import DEFAULT_OUTPUT


LABELS = {
    "clock": "Minutes + linear scoring rate",
    "expected_linear": "Predicted possessions + linear scoring rate",
    "expected_mlp": "Predicted possessions + MLP scoring rate",
    "oracle_linear": "Observed possessions + linear scoring rate",
    "oracle_mlp": "Observed possessions + MLP scoring rate",
}


def load_rate_model(directory, arm):
    path = directory / f"{arm}.pt"
    checkpoint = torch.load(path, weights_only=True)
    if checkpoint["arm"] != arm:
        raise ValueError(f"Unexpected scoring arm in {path}")
    state = checkpoint["state_dict"]
    model = RateScorer(arm == "possessions_mlp", state["base_log_rate"].exp())
    model.load_state_dict(state)
    return model.eval(), checkpoint["epoch"]


@torch.inference_mode()
def log_rates(model, split, batch_size):
    model.eval()
    return torch.cat([
        split.log_rates(model, slice(lo, lo + batch_size))
        for lo in range(0, len(split.rows), batch_size)
    ])


def count_metrics(predicted, log_rate, minutes, actual):
    error = predicted - actual
    return {
        "mean_predicted_per_team": predicted.mean(dim=0).tolist(),
        "mean_observed_per_team": actual.mean(dim=0).tolist(),
        "team_count_mae": error.abs().mean().item(),
        "combined_count_mae": error.sum(dim=1).abs().mean().item(),
        "nll": poisson_nll(log_rate, minutes, actual).mean().item(),
    }


def paired_margins(split, predictions, losses, seed):
    games, group = np.unique(split.source.game_ids[split.rows], return_inverse=True)
    draws = np.random.default_rng(seed).integers(len(games), size=(2000, len(games)))
    sizes = np.bincount(group)[draws].sum(axis=1)
    actual = (split.points[:, 0] - split.points[:, 1]).numpy()
    errors = {arm: np.abs((points[:, 0] - points[:, 1]).numpy() - actual)
              for arm, points in predictions.items()}
    comparisons = (("expected_linear", "clock"), ("expected_mlp", "clock"),
                   ("expected_linear", "oracle_linear"), ("expected_mlp", "oracle_mlp"))
    intervals = {}
    for arm, base in comparisons:
        deltas = {
            "poisson_nll": (losses[arm] - losses[base]).mean(dim=1).numpy(),
            "margin_mae": errors[arm] - errors[base],
        }
        intervals[f"{arm}_vs_{base}"] = {
            metric: np.quantile(
                np.bincount(group, weights=values)[draws].sum(axis=1) / sizes, [.025, .975],
            ).tolist()
            for metric, values in deltas.items()
        }
    return intervals


def report(output, result):
    rows = [
        "# Predicted possession exposure",
        "",
        "A separate Poisson count model estimates how many accepted possessions each team will have "
        "over a supplied duration. It uses the five-player lineups, player profiles, starting game state, "
        "and duration as exposure. The expected scoring total multiplies the estimated count by a frozen "
        "points-per-possession rate.",
        "",
        "All comparisons use the same accepted scoring points and the same realized duration horizon. "
        "The predicted-count arms do not take observed counts as model inputs. The observed-count arms "
        "use those counts to show the value of knowing the realized exposure.",
        "",
        "| Model | Dev Poisson loss | Test Poisson loss | Test margin MAE | Test sign accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, label in LABELS.items():
        dev = result["scoring"][arm]["dev"]["All durations"]
        test = result["scoring"][arm]["test"]["All durations"]
        accuracy = "—" if test["accuracy"] is None else f"{100 * test['accuracy']:.2f}%"
        rows.append(f"| {label} | {dev['nll']:.5f} | {test['nll']:.5f} | {test['margin_mae']:.4f} | {accuracy} |")
    rows += [
        "", "## Count estimates", "",
        "| Model | Dev team count MAE | Test team count MAE | Test total count MAE | Test Poisson loss |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, label in (("duration_only", "Duration only"), ("estimated", "Duration with profiles and game state")):
        dev = result["count_metrics"][arm]["dev"]
        test = result["count_metrics"][arm]["test"]
        rows.append(f"| {label} | {dev['team_count_mae']:.4f} | {test['team_count_mae']:.4f} | "
                    f"{test['combined_count_mae']:.4f} | {test['nll']:.5f} |")
    rows += [
        "", "## Differences on the same test games", "",
        "The 95% intervals resample entire games. Negative differences favor the first model.",
        "", "| Comparison | Poisson loss | Margin MAE |", "|---|---:|---:|",
    ]
    for name, bounds in result["paired_test_intervals"].items():
        first, second = name.split("_vs_")
        intervals = ["[" + ", ".join(f"{item:+.4f}" for item in pair) + "]" for pair in bounds.values()]
        rows.append(f"| {LABELS[first]} vs. {LABELS[second]} | " + " | ".join(intervals) + " |")
    test = result["coverage"]["test"]
    rows += [
        "",
        f"The test cohort includes {test['stints_with_possessions']:,} of {test['source_stints']:,} "
        f"stints and {test['home_possessions'] + test['away_possessions']:,} accepted possessions. "
        "Eligibility uses reconstructed play-by-play for evaluation. The reconstruction omits some "
        "possessions, including those crossing a stint boundary. For a forecast, supply a planned horizon "
        "and player profiles available at prediction time. This diagnostic used realized durations and "
        "same-season final player statistics.",
        "",
        "![Count-model training and development loss](loss.png)",
        "",
    ]
    (output / "RESULTS.md").write_text("\n".join(rows))


def run(data_dir, cache, scoring_dir, output, settings):
    if min(settings.epochs, settings.patience, settings.batch_size, settings.threads) < 1:
        raise ValueError("Training sizes and counts must be positive")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings.threads)
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    splits = {name: read_reconstruction(data_dir, cache, name) for name in ("train", "dev")}
    train, dev = splits["train"], splits["dev"]
    count_model, epoch, history = fit(
        "clock_linear", train._replace(points=train.counts), dev._replace(points=dev.counts), settings, output,
    )
    (output / "clock_linear.pt").rename(output / "possession_count.pt")

    scoring_result = json.loads((scoring_dir / "metrics.json").read_text())
    if Path(scoring_result["data_dir"]).resolve() != data_dir.resolve() or (
        Path(scoring_result["reconstruction_dir"]).resolve() != cache.resolve()
    ):
        raise ValueError("The scoring checkpoints must use the same prepared data and possession cache")
    if scoring_result["settings"]["seed"] != settings.seed:
        raise ValueError("The count and scoring runs must use the same seed")
    arms = ("clock_linear", "possessions_linear", "possessions_mlp")
    models, scoring_epochs = {}, {}
    for arm in arms:
        models[arm], scoring_epochs[arm] = load_rate_model(scoring_dir, arm)
        if scoring_epochs[arm] != scoring_result["best_epochs"][arm]:
            raise ValueError(f"Scoring run checkpoint epoch disagrees with its metrics for {arm}")

    print("Evaluating fixed count and scoring models on held-out games", flush=True)
    check_audit_split_separation(data_dir)
    splits["test"] = read_reconstruction(data_dir, cache, "test")
    metrics = {arm: {} for arm in LABELS}
    counts = {arm: {} for arm in ("duration_only", "estimated")}
    constant_count_log_rate = (train.counts.sum(dim=0) / train.minutes.sum()).log()
    for name in ("dev", "test"):
        split = splits[name]
        clock_exposure = split.minutes[:, None].expand(-1, 2)
        count_log_rates = log_rates(count_model, split, settings.batch_size)
        expected_counts = count_log_rates.exp() * clock_exposure
        counts["estimated"][name] = count_metrics(expected_counts, count_log_rates, clock_exposure, split.counts)
        counts["duration_only"][name] = count_metrics(
            constant_count_log_rate.exp() * clock_exposure, constant_count_log_rate, clock_exposure, split.counts,
        )
        clock, linear, mlp = [log_rates(models[arm], split, settings.batch_size) for arm in arms]
        specifications = {
            "clock": (clock, clock_exposure),
            "expected_linear": (linear, expected_counts),
            "expected_mlp": (mlp, expected_counts),
            "oracle_linear": (linear, split.counts),
            "oracle_mlp": (mlp, split.counts),
        }
        predictions, losses = {}, {}
        for arm, (rate, exposure) in specifications.items():
            predictions[arm] = rate.exp() * exposure
            losses[arm] = poisson_nll(rate, exposure, split.points)
            metrics[arm][name] = evaluate(split, predictions[arm], losses[arm])
        np.savez_compressed(
            output / f"{name}_predictions.npz",
            **{arm: values.numpy() for arm, values in predictions.items()},
            expected_counts=expected_counts.numpy(),
            actual_counts=split.counts.numpy(),
            actual_points=split.points.numpy(),
            game_ids=split.source.game_ids[split.rows].astype(str),
            stint_ids=split.source.stint_ids[split.rows].astype(str),
            duration_seconds=split.source.duration_seconds[split.rows],
        )
    result = {
        "settings": asdict(settings),
        "scoring_model_dir": str(scoring_dir.resolve()),
        "count_epoch": epoch,
        "count_history": history,
        "scoring_epochs": scoring_epochs,
        "coverage": {name: coverage(split) for name, split in splits.items()},
        "count_metrics": counts,
        "scoring": metrics,
        "paired_test_intervals": paired_margins(splits["test"], predictions, losses, settings.seed),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    report(output, result)
    plot_loss(output, {"clock_linear": history})
    print(f"Results written to {output}", flush=True)
    return result


def main():
    defaults = Settings(threads=2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_OUTPUT / "possession_data")
    parser.add_argument("--scoring-model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = vars(parser.parse_args())
    model_dir = args.pop("scoring_model_dir") or DEFAULT_OUTPUT / "possession_models" / f"seed_{args['seed']}"
    run(args.pop("data_dir"), args.pop("cache"), model_dir, args.pop("output_dir"), Settings(**args))


if __name__ == "__main__":
    main()
