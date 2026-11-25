"""Compare uniform and learned weights on full player-pair outer products."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR
from experiments.stints_ridge_pairs.run import Settings, run as run_comparison

from .model import StintOuterProductModel


DEFAULT_SETTINGS = Settings(batch_size=512, epochs=6, patience=3, threads=6)
MODEL_FACTORIES = {
    "uniform_features": partial(StintOuterProductModel, attention=False),
    "attention_features": partial(StintOuterProductModel, attention=True),
}
LABELS = {
    "ridge": "Ridge",
    "uniform_features": "Uniform feature weights",
    "attention_features": "Learned feature attention",
}


def run(data_dir: Path, output: Path, settings: Settings = DEFAULT_SETTINGS):
    return run_comparison(
        data_dir,
        output,
        settings,
        model_factories=MODEL_FACTORIES,
        labels=LABELS,
        title="Stint margin with outer-product feature attention",
        group_training_games=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-stint-seconds", type=float, default=DEFAULT_SETTINGS.min_stint_seconds)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS.batch_size)
    parser.add_argument("--epochs", type=int, default=DEFAULT_SETTINGS.epochs)
    parser.add_argument("--patience", type=int, default=DEFAULT_SETTINGS.patience)
    parser.add_argument("--seed", type=int, default=DEFAULT_SETTINGS.seed)
    parser.add_argument("--threads", type=int, default=DEFAULT_SETTINGS.threads)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_SETTINGS.learning_rate)
    args = vars(parser.parse_args())
    run(args.pop("data_dir"), args.pop("output_dir"), Settings(**args))


if __name__ == "__main__":
    main()
