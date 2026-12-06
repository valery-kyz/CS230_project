"""Run the matched whole-game comparisons with the existing Keras pipeline."""

from itertools import product
import json
from pathlib import Path

from .data.prepare import prepare
from .evaluate import evaluate
from .seasons import DEMO_PROFILE_TIMING, DEMO_TRAINING_SEASONS
from .train import train


def compare(raw_dir, output_dir, *, profile_dirs=(), timings=(DEMO_PROFILE_TIMING,),
            windows=(DEMO_TRAINING_SEASONS,), seeds=(42, 43, 44), epochs=150, model="all"):
    output = Path(output_dir).resolve()
    seeds = tuple(dict.fromkeys(seeds))

    if not seeds or any(seed < 0 or seed >= 2**32 for seed in seeds) or epochs < 1:
        raise ValueError("Use uint32 seeds and a positive epoch count")
    if output.is_relative_to(Path(raw_dir).resolve()):
        raise ValueError("Comparison output must be outside the raw input directory")

    output.mkdir(parents=True)
    results = []

    # Fit each combination of profile timing, training window, and seed.
    for timing, window in product(dict.fromkeys(timings), dict.fromkeys(windows)):
        runs = []
        for seed in seeds:
            folder = output / timing / f"{window}_seasons" / f"seed_{seed}"
            data_dir, run_dir = folder / "data", folder / "run"

            print(f"{timing}, {window} training seasons, seed {seed}", flush=True)
            manifest = prepare(raw_dir, data_dir, training_seasons=window, profile_timing=timing,
                               profile_dirs=profile_dirs, seed=seed)
            train(data_dir, run_dir, model=model, epochs=epochs)
            metrics = evaluate(run_dir)

            runs.append({"seed": seed, "run_dir": str(run_dir.relative_to(output)), "models": metrics["models"],
                         "games": {name: part["count"] for name, part in manifest["partitions"].items()},
                         "test_profile_coverage": manifest["partitions"]["test"]["profile_coverage"]})

        # Average the metrics from the completed seeds.
        means = {name: {metric: sum(run["models"][name][metric] for run in runs) / len(runs)
                        for metric in values} for name, values in runs[0]["models"].items()}
        results.append({"profile_timing": timing, "training_seasons": window, "models": means, "runs": runs})
        (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    return results
