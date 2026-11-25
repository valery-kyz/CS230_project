"""Compare actual-overlap winner models on matched recent-season games."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"
ARMS = ("recent_only", "all_six")
SEEDS = (42, 43, 44)
SPLITS = ("dev", "test")
METRICS = ("accuracy", "log_loss")


def read_json(path):
    return json.loads(path.read_text())


def same_file_contents(first, second):
    if first.samefile(second):
        return True
    with first.open("rb") as a, second.open("rb") as b:
        return hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()


def score_predictions(run_dir, data_dir, split, reported):
    with np.load(run_dir / f"{split}_predictions.npz", allow_pickle=False) as predictions:
        games = predictions["game_ids"]
        indices = predictions["source_indices"]
        margins = predictions["target_margin"]
        logits = predictions["logits"].astype(np.float64)
    if (margins.ndim != 1 or not len(margins)
            or any(array.shape != margins.shape for array in (games, indices, logits))
            or len(np.unique(games)) != len(games) or np.any(margins == 0)
            or not np.isfinite(margins).all() or not np.isfinite(logits).all()):
        raise ValueError(f"Invalid aligned winner predictions in {run_dir} for {split}")
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(margins, data["score"], err_msg=f"Target margins differ for {run_dir}/{split}")
    data_indices = np.load(data_dir / f"{split}_source_indices.npy", allow_pickle=False)
    np.testing.assert_array_equal(indices, data_indices, err_msg=f"Source indices differ for {run_dir}/{split}")
    winners = margins > 0
    per_game = np.column_stack(((logits > 0) == winners, np.logaddexp(0.0, logits) - winners * logits))
    scores = dict(zip(METRICS, per_game.mean(axis=0).tolist()))
    if reported["games"] != len(games) or any(
        not np.isclose(scores[key], reported[key], rtol=1e-7, atol=1e-9) for key in METRICS
    ):
        raise ValueError(f"Saved {split} metrics disagree with prediction replay in {run_dir}")
    return games, indices, margins, per_game


def load_seed(output, seed):
    directories = {arm: output / arm / f"seed_{seed}" for arm in ARMS}
    configs = {arm: read_json(path / "config.json") for arm, path in directories.items()}
    data_dirs = {arm: Path(config["data_dir"]) for arm, config in configs.items()}
    for config in configs.values():
        if (config["variant"] != "cross_coplay" or config["seed"] != seed
                or config["smoke_test_only"] or config["test_used_during_training"]
                or config["model_config"]["objective"] != "bce"
                or config["model_config"]["model_config"]["prior_mode"] != "coplay"):
            raise ValueError(f"Expected full actual-overlap winner model fits for seed {seed}")
    first, second = (configs[arm] for arm in ARMS)
    if (first["settings"] != second["settings"] or first["parameters"] != second["parameters"]
            or first["model_config"]["model_config"] != second["model_config"]["model_config"]):
        raise ValueError(f"Training settings or model architecture differ for seed {seed}")

    files = ["preprocessing.json"] + [
        f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet", "_source_indices.npy")
    ]
    for name in files:
        if not same_file_contents(*(data_dirs[arm] / name for arm in ARMS)):
            raise ValueError(f"Prepared {name} differs between paired arms for seed {seed}")

    result = {"seed": seed, "arms": {}}
    raw = {}
    for arm, path in directories.items():
        metrics = read_json(path / "metrics.json")
        measured = {"dev": metrics["splits"]["dev"], "test": read_json(path / "test_metrics.json")}
        raw[arm] = {split: score_predictions(path, data_dirs[arm], split, measured[split]) for split in SPLITS}
        result["arms"][arm] = dict(train_games=metrics["splits"]["train"]["games"],
            best_epoch=metrics["best_epoch"],
            **{split: {key: measured[split][key] for key in ("games", *METRICS)} for split in SPLITS})
    if result["arms"]["all_six"]["train_games"] <= result["arms"]["recent_only"]["train_games"]:
        raise ValueError(f"Expanded arm must include additional training games for seed {seed}")
    for split in SPLITS:
        recent, expanded = (raw[arm][split] for arm in ARMS)
        for name, a, b in zip(("game IDs", "source indices", "target margins"), recent[:3], expanded[:3]):
            np.testing.assert_array_equal(a, b, err_msg=f"Paired {split} {name} differ for seed {seed}")
    result["test_difference"] = dict(zip(METRICS, (raw["all_six"]["test"][3] - raw["recent_only"]["test"][3]).mean(axis=0).tolist()))
    return result, raw


def clustered_intervals(game_ids, changes, draws=10000):
    games, inverse = np.unique(game_ids, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.column_stack([np.bincount(inverse, weights=column) for column in changes.T])
    rng = np.random.default_rng(42)
    samples = np.empty((draws, len(METRICS)))
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        indices = rng.integers(len(games), size=(stop - start, len(games)))
        samples[start:stop] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1, keepdims=True)
    limits = np.quantile(samples, (0.025, 0.975), axis=0).T
    return dict(unit="game_id", unique_games=len(games), draws=draws,
                confidence_level=0.95, intervals=dict(zip(METRICS, limits.tolist())))


def markdown(comparison):
    seed_rows = comparison["per_seed"]
    means = comparison["mean_metrics"]
    paired = comparison["paired_test"]
    intervals = paired["bootstrap"]["intervals"]
    counts = {arm: [row["arms"][arm]["train_games"] for row in seed_rows] for arm in ARMS}
    lines = ["# Actual-overlap winner prediction with three or six training seasons", "",
             "Both arms use the same validation and test games from 2023–24 through 2025–26 within each split. The six-season arm adds "
             "the 2020–21 through 2022–23 games to training. Both use audited `profiles_v2` cleaning and one "
             "preprocessor per seed fitted on their common recent training profiles. The inputs are retrospective "
             "and use final same-season profiles for the relevant season phase, actual player minutes, and observed overlap.", "",
             "| Training data | Training games per split | Validation accuracy | Validation log loss | Test accuracy | Test log loss |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in zip(ARMS, ("Three recent seasons", "All six seasons")):
        low, high = min(counts[arm]), max(counts[arm])
        train_count = f"{low:,}" if low == high else f"{low:,}–{high:,}"
        dev, test = (means[arm][split] for split in SPLITS)
        lines.append(f"| {label} | {train_count} | {dev['accuracy']:.2%} | {dev['log_loss']:.4f} | "
                     f"{test['accuracy']:.2%} | {test['log_loss']:.4f} |")
    acc_low, acc_high = (100 * bound for bound in intervals["accuracy"])
    loss_low, loss_high = intervals["log_loss"]
    lines += ["", "The table averages the seeded fits. Log loss is better when lower.", "",
              f"Across **{paired['predictions']:,} paired test predictions** on **{paired['bootstrap']['unique_games']:,} unique games**, "
              f"adding the older training games changed accuracy by **{100 * paired['difference']['accuracy']:+.2f} percentage points** "
              f"(95% interval {acc_low:+.2f} to {acc_high:+.2f}) and log loss by **{paired['difference']['log_loss']:+.4f}** "
              f"(95% interval {loss_low:+.4f} to {loss_high:+.4f}). The bootstrap holds fitted models fixed "
              "and resamples whole games, keeping repeated test appearances together.", "",
              "## By split", "",
              "| Seed | Validation games | Test games | Validation accuracy, three / six | Validation log loss, three / six | Test accuracy, three / six | Test log loss, three / six |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in seed_rows:
        a, b = (row["arms"][arm] for arm in ARMS)
        lines.append(f"| {row['seed']} | {a['dev']['games']:,} | {a['test']['games']:,} | "
                     f"{a['dev']['accuracy']:.2%} / {b['dev']['accuracy']:.2%} | "
                     f"{a['dev']['log_loss']:.4f} / {b['dev']['log_loss']:.4f} | "
                     f"{a['test']['accuracy']:.2%} / {b['test']['accuracy']:.2%} | "
                     f"{a['test']['log_loss']:.4f} / {b['test']['log_loss']:.4f} |")
    lines.extend(["", "Regenerate the report from saved predictions with "
                  "`.venv/bin/python -m experiments.whole_game_training_seasons.report`."])
    return "\n".join(lines) + "\n"


def write_report(output_dir=DEFAULT_OUTPUT, seeds=SEEDS):
    output = Path(output_dir)
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Require distinct paired split seeds")
    rows, raw = zip(*(load_seed(output, seed) for seed in seeds))
    means = {arm: {split: {key: float(np.mean([r["arms"][arm][split][key] for r in rows]))
                           for key in METRICS} for split in SPLITS} for arm in ARMS}
    ids = np.concatenate([record["recent_only"]["test"][0] for record in raw])
    predictions = {arm: np.concatenate([record[arm]["test"][3] for record in raw]) for arm in ARMS}
    changes = predictions["all_six"] - predictions["recent_only"]
    result = dict(status="complete", seeds=seeds, per_seed=rows, mean_metrics=means,
                  paired_test=dict(predictions=len(ids),
                     pooled_metrics={arm: dict(zip(METRICS, predictions[arm].mean(axis=0).tolist())) for arm in ARMS},
                     difference=dict(zip(METRICS, changes.mean(axis=0).tolist())),
                     bootstrap=clustered_intervals(ids, changes)))
    report = markdown(result)
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(report)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    write_report(args.output_dir)


if __name__ == "__main__":
    main()
