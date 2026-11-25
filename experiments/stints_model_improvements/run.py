"""Run the three controlled improvement steps, then freeze/evaluate all models."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_shared_mlp.run import _matched_cohort
from experiments.stints_outcome_labels.train import read_json, write_json
from . import train


SEEDS = (42, 43, 44)
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/three_steps_min60"
DEFAULT_SHUFFLED = train.REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43_min60"


def experiment_configs(parent="baseline"):
    regularization = [
        dict(experiment_name="baseline", stage="regularization", variant="mlp", embedding_l2=1e-4),
        dict(experiment_name="low_l2", stage="regularization", variant="mlp", embedding_l2=1e-6),
        dict(experiment_name="no_l2", stage="regularization", variant="mlp", embedding_l2=0.),
        dict(experiment_name="no_identity", stage="regularization", variant="mlp", embedding_l2=0., identity_disabled=True),
    ]
    selected = next(row for row in regularization if row["experiment_name"] == parent)
    context = [
        dict(experiment_name="context_only", stage="context", variant="context_only", embedding_l2=0.),
        dict(experiment_name="context_no_identity", stage="context", variant="mlp_context", embedding_l2=0.,
             identity_disabled=True, parent_experiment="no_identity"),
        dict(experiment_name="context_embeddings", stage="context", variant="mlp_context",
             embedding_l2=selected["embedding_l2"], parent_experiment=parent),
    ]
    additive = [dict(experiment_name="additive", stage="additive", variant="additive", embedding_l2=0.),
                dict(experiment_name="additive_context", stage="additive", variant="additive_context",
                     embedding_l2=0., parent_experiment="additive")]
    return regularization, context, additive


def choose_embedding_parent(root, policy, seeds=SEEDS):
    values = {}
    for name in ("baseline", "low_l2", "no_l2"):
        values[name] = sum(read_json(Path(root) / policy / name / f"seed_{seed}" / "metrics.json")
            ["dev"]["metrics"]["outcome_bce"] for seed in seeds) / len(seeds)
    return min(values, key=lambda name: (values[name], name)), values


def run_configuration(base_config, specification, seed):
    config = dict(base_config, seed=seed)
    for key in ("experiment_name", "stage", "variant", "identity_disabled", "parent_experiment"):
        config[key] = specification.get(key, train.DEFAULTS[key])
    config["model_config"] = dict(base_config["model_config"], embedding_l2=specification["embedding_l2"])
    return train.validate_config(config)


def fit_policy(root, policy, directory, config=None, seeds=SEEDS):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    config = train.validate_config(config)
    cache = train.load_cache(directory, feature_count=config["model_config"]["feature_count"])

    def fit(specification):
        for seed in seeds:
            destination = root / policy / specification["experiment_name"] / f"seed_{seed}"
            selected = run_configuration(config, specification, seed)
            if (destination / "metrics.json").is_file():
                saved = read_json(destination / "config.json")
                if any(saved.get(key) != value for key, value in selected.items()):
                    raise ValueError(f"Existing run configuration differs: {destination}")
                print(f"Keeping {policy}/{specification['experiment_name']}/seed_{seed}", flush=True)
            else:
                print(f"Fitting {policy}/{specification['experiment_name']}/seed_{seed}", flush=True)
                train.run(directory, destination, selected, cache=cache)

    regularization, _, _ = experiment_configs()
    for specification in regularization:
        fit(specification)
    parent, means = choose_embedding_parent(root, policy, seeds)
    write_json(root / policy / "context_parent.json", dict(
        selected_parent=parent, mean_dev_bce=means, criterion="mean dev outcome BCE across seeds",
        candidates=["baseline", "low_l2", "no_l2"], test_used=False))
    _, context, additive = experiment_configs(parent)
    for specification in context + additive:
        fit(specification)
    del cache
    gc.collect()


def run(output_dir=DEFAULT_OUTPUT, chronological_data=train.DEFAULT_DATA,
        shuffled_data=DEFAULT_SHUFFLED, config=None, seeds=SEEDS, *, parallel=True, evaluate_test=True):
    config = train.validate_config(config)
    root = Path(output_dir).resolve()
    directories = dict(chronological=Path(chronological_data).resolve(), shuffled=Path(shuffled_data).resolve())
    cohort = _matched_cohort(directories)
    if cohort["min_stint_seconds_inclusive"] != 60:
        raise ValueError("Use the fixed inclusive 60-second cohort")
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Require three distinct nonnegative seeds")
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(config=config, seeds=list(seeds), datasets={key: str(value) for key, value in directories.items()},
        cohort=cohort, stages=["regularization", "context", "additive"], expected_runs=54,
        checkpoint_metric="val_outcome_bce", context_parent_selected_on_mean_dev_only=True,
        test_after_all_checkpoints_frozen=True, evaluate_test=evaluate_test)
    manifest_path = root / "matrix.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("Matrix configuration differs; use a fresh output root")
    else:
        write_json(manifest_path, manifest)
    if parallel:
        workers = []
        try:
            for policy in directories:
                log = (root / f"{policy}_training.log").open("a")
                command = [sys.executable, "-u", "-m", "experiments.stints_model_improvements.run",
                           "--worker-policy", policy, "--output-dir", str(root)]
                workers.append((policy, subprocess.Popen(command, cwd=train.REPO, stdout=log, stderr=subprocess.STDOUT), log))
            observed = -1
            while any(process.poll() is None for _, process, _ in workers):
                count = len(list(root.glob("*/*/seed_*/metrics.json")))
                if count != observed:
                    print(f"Completed fits: {count}/54", flush=True)
                    observed = count
                if any(process.poll() not in (None, 0) for _, process, _ in workers):
                    raise RuntimeError("A worker failed; inspect the corresponding training log")
                time.sleep(1)
            if any(process.returncode != 0 for _, process, _ in workers):
                raise RuntimeError("A training worker failed; inspect policy training logs")
        finally:
            for _, process, log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for policy, directory in directories.items():
            fit_policy(root, policy, directory, config, seeds)
    completed = list(root.glob("*/*/seed_*/metrics.json"))
    if len(completed) != 54:
        raise ValueError("All 54 runs must finish before final tests")
    if evaluate_test:
        for policy, directory in directories.items():
            cache = train.load_cache(directory, training=False, feature_count=config["model_config"]["feature_count"])
            for path in sorted((root / policy).glob("*/seed_*/metrics.json")):
                if not read_json(path).get("test_evaluated"):
                    print(f"Final test: {path.parent.relative_to(root)}", flush=True)
                    train.evaluate(path.parent, cache=cache)
            del cache
            gc.collect()
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chronological-data", type=Path, default=train.DEFAULT_DATA)
    parser.add_argument("--shuffled-data", type=Path, default=DEFAULT_SHUFFLED)
    parser.add_argument("--worker-policy", choices=("chronological", "shuffled"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()
    if args.worker_policy:
        manifest = read_json(args.output_dir / "matrix.json")
        fit_policy(args.output_dir, args.worker_policy, manifest["datasets"][args.worker_policy],
                   manifest["config"], tuple(manifest["seeds"]))
    else:
        result = run(args.output_dir, args.chronological_data, args.shuffled_data,
                     dict(epochs=args.epochs), parallel=not args.sequential, evaluate_test=not args.no_test)
        print({key: value for key, value in result.items() if key not in {"comparisons", "paired_comparisons"}}, flush=True)


if __name__ == "__main__":
    main()
