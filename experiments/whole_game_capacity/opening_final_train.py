"""Replay the saved chronological training configurations using same-season final profiles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = Path(__file__).resolve().parent / "artifacts"
REFERENCE = BASE / "opening_forward_ridge"
FINAL = BASE / "opening_final_forward_ridge"
SEASONS = ("2023-24", "2024-25", "2025-26")


def fit(reference):
    relative = reference.parent.relative_to(REFERENCE)
    season, run, model = relative.parts
    settings = json.loads(reference.read_text())
    protocol = settings["protocol"]
    if settings["model"] != model or protocol["season"] != season or protocol["ridge_offsets"] != "forward":
        raise ValueError(f"Inconsistent reference settings in {reference}")
    cmd = [sys.executable, "-m", "experiments.whole_game_capacity.opening_forward_fit",
           "--season-final", "--season", season, "--policy", "forward", "--model", model,
           "--training-seed", str(settings["training_seed"]), "--batch-size", str(settings["batch_size"]),
           "--learning-rate", str(settings["learning_rate"])]
    for name in ("scorer_dropout", "teammate_qk_l2", "teammate_row_l2"):
        if name in protocol:
            cmd.extend(["--" + name.replace("_", "-"), str(protocol[name])])
    destination = FINAL / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    log = destination.with_suffix(".log")
    with log.open("a") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
    saved = json.loads((destination / "result.json").read_text())
    for name in ("model", "training_seed", "batch_size", "learning_rate", "epochs", "trainable_parameters"):
        if saved[name] != settings[name]:
            raise ValueError(f"{name} differs from reference at {relative}")
    print(f"Ready {season} {run}/{model}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", nargs="+", choices=SEASONS, default=SEASONS)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for var, default in {"TF_NUM_INTRAOP_THREADS": "3", "TF_NUM_INTEROP_THREADS": "1",
                         "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                         "VECLIB_MAXIMUM_THREADS": "1"}.items():
        os.environ.setdefault(var, default)
    jobs = []
    for season in args.season:
        if not (FINAL / season / "ridge" / "result.json").is_file():
            raise FileNotFoundError(f"Prepare the season-end forward ridge for {season} first")
        settings = sorted((REFERENCE / season).glob("forward*/*/result.json"))
        if not settings:
            raise ValueError(f"No chronological reference settings for {season}")
        jobs.extend(settings)
    # Fit the five reference seeds first to make the main model available while the controls train.
    def priority(path):
        season, run, model = path.parent.relative_to(REFERENCE).parts
        original = model == "original" and (run == "forward" or run.startswith("forward_seed_"))
        return not original, -int(season[:4]), run, model

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fit, sorted(jobs, key=priority)))


if __name__ == "__main__":
    main()
