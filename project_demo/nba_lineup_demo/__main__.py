"""Command line for the lineup demo."""

import argparse
import json
import logging
from pathlib import Path
import sys

from . import MODEL_IDS, configure_demo_threads
from .seasons import COMPARISON_TIMINGS, DEMO_PROFILE_TIMING, DEMO_TRAINING_SEASONS, TRAINING_WINDOWS

RAW_DIR = Path("data/raw_9seasons")
DATA_DIR = Path("artifacts/data")
RUN_DIR = Path("artifacts/run")


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m nba_lineup_demo",
        description="Prepare, train, and inspect NBA lineup models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Collect the raw snapshot.")
    download.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    download.add_argument("--stage", choices=("all", "profiles", "stints", "boxscores"), default="all")

    prepare = commands.add_parser("prepare", help="Build the eligible cohort and model inputs.")
    prepare.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    prepare.add_argument("--output-dir", type=Path, default=DATA_DIR, help="New or empty directory for prepared data.")
    prepare.add_argument("--split-strategy", choices=("shuffled", "chronological"), default="shuffled")

    train = commands.add_parser("train", help="Fit and save the selected models.")
    train.add_argument("--data-dir", type=Path, default=DATA_DIR)
    train.add_argument("--output-dir", type=Path, default=RUN_DIR, help="New or empty directory for the training run.")
    train.add_argument("--model", choices=("all", *MODEL_IDS), default="all")
    train.add_argument("--epochs", type=int, default=150)
    train.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate (default 0.001).")
    train.add_argument("--batch-size", type=int, default=64, help="Attention batch size (default 64).")
    train.add_argument("--debug", action="store_true")
    train.add_argument("--profile-batch", nargs=2, type=int, metavar=("START", "END"))

    compare = commands.add_parser("compare", help="Run the earlier shuffled nine-season comparison.")
    compare.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    compare.add_argument("--profile-dir", type=Path, action="append", default=[],
                         help="Directory with supplementary profiles.parquet and feature_manifest.json. Repeat as needed.")
    compare.add_argument("--output-dir", type=Path, default=Path("artifacts/comparison"))
    compare.add_argument("--profile-timing", nargs="+", choices=COMPARISON_TIMINGS, default=(DEMO_PROFILE_TIMING,),
                         help=f"Player profile policy (default {DEMO_PROFILE_TIMING}).")
    compare.add_argument("--training-seasons", nargs="+", type=int, choices=TRAINING_WINDOWS,
                         default=(DEMO_TRAINING_SEASONS,),
                         help=f"Training windows (default {DEMO_TRAINING_SEASONS} seasons).")
    compare.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    compare.add_argument("--epochs", type=int, default=150)
    compare.add_argument("--model", choices=("all", *MODEL_IDS), default="all")

    evaluate = commands.add_parser("evaluate", help="Score saved models on one prepared partition.")
    evaluate.add_argument("--run-dir", type=Path, default=RUN_DIR)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="test")

    inspect = commands.add_parser("inspect", help="Show one game's inputs and model diagnostics.")
    inspect.add_argument("--run-dir", type=Path, default=RUN_DIR)
    inspect.add_argument("--model", choices=MODEL_IDS, default="coplay_attention")
    inspect.add_argument("--game-id", required=True)
    inspect.add_argument("--player-id", type=int)

    predict = commands.add_parser("predict", help="Predict one game from JSON.")
    predict.add_argument("--bundle", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--prepared", action="store_true", help="Score already normalized model inputs.")

    return parser


def main(argv=None):
    args = _parser().parse_args(argv)

    try:
        if args.command in ("evaluate", "inspect", "predict"):
            configure_demo_threads()

        # Import only the dependencies for the selected command.
        match args.command:
            case "download":
                from .download import acquire

                logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
                return acquire(args.raw_dir, args.stage)

            case "prepare":
                from .data.prepare import prepare

                manifest = prepare(args.raw_dir, args.output_dir, args.split_strategy)
                print(f"Prepared data at {args.output_dir}")

                if manifest["acquisition_gaps"]:
                    print(f"Unresolved games: {len(manifest['acquisition_gaps'])}", file=sys.stderr)

            case "train":
                from .train import train

                train(args.data_dir, args.output_dir, args.model, args.epochs,
                      args.debug, args.profile_batch, learning_rate=args.learning_rate, batch_size=args.batch_size)

            case "compare":
                from .compare import compare

                compare(args.raw_dir, args.output_dir, profile_dirs=args.profile_dir,
                        timings=args.profile_timing, windows=args.training_seasons,
                        seeds=args.seeds, epochs=args.epochs, model=args.model)
                print(f"Comparison saved to {args.output_dir / 'comparison.json'}")

            case "evaluate":
                from .evaluate import evaluate

                print(json.dumps(evaluate(args.run_dir, args.split), indent=2, allow_nan=False))

            case "inspect":
                from .inspect import inspect_game

                result = inspect_game(args.run_dir, args.model, args.game_id, args.player_id)
                print(json.dumps(result, indent=2, allow_nan=False))

            case "predict":
                from .inference import load_bundle

                bundle = load_bundle(args.bundle)
                request = json.loads(args.input.read_text())
                score = bundle.predict_prepared if args.prepared else bundle.predict_raw
                print(json.dumps(score(request), indent=2, allow_nan=False))

    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
