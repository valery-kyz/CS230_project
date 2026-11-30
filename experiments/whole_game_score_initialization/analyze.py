"""Compare zero and Glorot score kernels on paired demo games."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..whole_game_training_seasons.report import clustered_intervals


INITIALIZERS = ("zero", "glorot")
PARTITIONS = ("validation", "test")
METRICS = ("winner_accuracy", "win_log_loss")


def read_predictions(path):
    predictions = pd.read_parquet(path).set_index("game_id").sort_index()
    if predictions.empty or not predictions.index.is_unique or predictions.index.hasnans:
        raise ValueError(f"Expected distinct game IDs in {path}")
    if not predictions.home_win.isin([0, 1]).all():
        raise ValueError(f"Invalid home-win labels in {path}")
    wins = predictions.home_win.to_numpy(dtype=bool)
    logits = predictions.total_logit.to_numpy(dtype=float)
    if not np.isfinite(logits).all():
        raise ValueError(f"Nonfinite logits in {path}")
    np.testing.assert_allclose(np.exp(-np.logaddexp(0, -logits)), predictions.home_win_probability,
                               atol=1e-7, rtol=1e-7, err_msg=str(path))
    predictions["winner_accuracy"] = ((logits > 0) == wins).astype(float)
    predictions["win_log_loss"] = np.logaddexp(0.0, np.where(wins, -logits, logits))
    return predictions


def analyze(results, seeds, bootstrap):
    per_seed = {}
    paired = {split: {} for split in PARTITIONS}
    for seed in seeds:
        directories = {name: results / f"seed_{seed}" / name for name in INITIALIZERS}
        metadata = {name: json.loads((path / "metrics.json").read_text())
                    for name, path in directories.items()}
        summary = {"selected_epoch": {name: data["selected_epoch"] for name, data in metadata.items()}}
        for split in PARTITIONS:
            frames = {name: read_predictions(path / f"predictions-{split}.parquet")
                      for name, path in directories.items()}
            zero, glorot = frames["zero"], frames["glorot"]
            pd.testing.assert_index_equal(zero.index, glorot.index)
            np.testing.assert_array_equal(zero.home_win, glorot.home_win)
            np.testing.assert_allclose(zero.base_logit, glorot.base_logit, atol=1e-9, rtol=1e-9)
            deltas = glorot[list(METRICS)] - zero[list(METRICS)]
            paired[split][seed] = deltas
            means = {name: frame[list(METRICS)].mean().to_dict() for name, frame in frames.items()}
            for name, data in metadata.items():
                if split in data and all(key in data[split] for key in METRICS):
                    np.testing.assert_allclose(list(means[name].values()), [data[split][k] for k in METRICS],
                                               rtol=0, atol=1e-8, err_msg=f"{seed} {name} {split}")
            summary[split] = {
                "games": len(zero), **means, "glorot_minus_zero": deltas.mean().to_dict(),
                "only_glorot_correct": int((deltas.winner_accuracy > 0).sum()),
                "only_zero_correct": int((deltas.winner_accuracy < 0).sum()),
            }
        if len(paired["validation"][seed].index.intersection(paired["test"][seed].index)):
            raise ValueError(f"Validation and test partitions overlap in seed {seed}")
        per_seed[seed] = summary

    mean = {}
    for split, rounds in paired.items():
        if len({len(frame) for frame in rounds.values()}) != 1:
            raise ValueError(f"Expected equal-sized demo {split} splits")
        differences = pd.concat(rounds.values())
        section = {"unique_games": differences.index.nunique()}
        for name in (*INITIALIZERS, "glorot_minus_zero"):
            section[name] = {key: float(np.mean([fit[split][name][key] for fit in per_seed.values()]))
                             for key in METRICS}
        if bootstrap:
            intervals = clustered_intervals(differences.index.to_numpy(),
                                            differences.to_numpy(), draws=bootstrap)["intervals"]
            section["paired_95pct_interval"] = {
                key: {"lower": limits[0], "upper": limits[1]}
                for key, limits in zip(METRICS, (intervals["accuracy"], intervals["log_loss"]), strict=True)
            }
        mean[split] = section
    return {"seeds": seeds, "bootstrap_draws": bootstrap, "per_seed": per_seed, "mean": mean}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--bootstrap", type=int, default=4000, help="Paired game draws. Use 0 to skip intervals.")
    parser.add_argument("--output", type=Path, help="JSON path (default: summary.json in results directory).")
    args = parser.parse_args()
    if args.bootstrap < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Bootstrap draws must be nonnegative and seeds must be distinct.")
    summary = analyze(args.results, args.seeds, args.bootstrap)
    output = args.output or args.results / "summary.json"
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Partition   Seed    Zero accuracy   Glorot accuracy   Zero log loss   Glorot log loss")
    for split in PARTITIONS:
        rows = [(seed, fit[split]) for seed, fit in summary["per_seed"].items()]
        for name, row in [*rows, ("mean", summary["mean"][split])]:
            zero, glorot = row["zero"], row["glorot"]
            print(f"{split:10}  {str(name):4}  {zero['winner_accuracy']:13.2%}"
                  f"  {glorot['winner_accuracy']:15.2%}  {zero['win_log_loss']:14.4f}"
                  f"  {glorot['win_log_loss']:15.4f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
