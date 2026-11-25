"""Compare 8D learned-only player vectors, with and without game context."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_shared_mlp.run import _matched_cohort
from experiments.stints_outcome_labels.train import read_json, write_json
from . import train


SEEDS = (42, 43, 44)
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/embedding_only_min60"
DEFAULT_SHUFFLED = train.REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43_min60"


def specifications():
    return [dict(experiment_name="embeddings", stage="regularization", variant="embedding_only", embedding_l2=1e-6),
            dict(experiment_name="embeddings_no_l2", stage="regularization", variant="embedding_only", embedding_l2=0.),
            dict(experiment_name="embeddings_context", stage="context", variant="embedding_context", embedding_l2=1e-6,
                 parent_experiment="embeddings"),
            dict(experiment_name="embeddings_context_no_l2", stage="context", variant="embedding_context", embedding_l2=0.,
                 parent_experiment="embeddings_no_l2")]


def selected_config(config, specification, seed):
    result = dict(config, seed=seed,
        model_config=dict(config["model_config"], embedding_l2=specification["embedding_l2"]))
    result.update({key: specification.get(key, train.DEFAULTS[key])
                   for key in ("experiment_name", "stage", "variant", "parent_experiment")})
    return train.validate_config(result)


def _completed_run(output, directory, config, *, cache=None):
    """Require a complete frozen run before reusing it or opening final tests."""
    output, directory = Path(output), Path(directory).resolve()

    def require(condition, message):
        if not condition:
            raise ValueError(f"{output}: {message}")

    for filename in ("config.json", "metrics.json", "best.keras", "vocabulary.json"):
        require((output / filename).is_file(), f"Incomplete frozen run: missing {filename}")
    require((output / "best.keras").stat().st_size > 0, "Frozen checkpoint is empty")
    try:
        saved = read_json(output / "config.json")
        metrics = read_json(output / "metrics.json")
        vocabulary = train.data.validate_vocabulary(read_json(output / "vocabulary.json"))
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{output}: Invalid frozen run metadata") from error
    require(isinstance(saved, dict) and all(saved.get(key) == value for key, value in config.items()),
            "Existing run config differs")
    require(isinstance(saved.get("data_dir"), str) and Path(saved["data_dir"]).resolve() == directory,
            "Frozen run dataset path differs")
    expected_inputs = {"home_ids", "away_ids", "minutes"}
    if config["variant"] == "embedding_context":
        expected_inputs.add("context")
    require(saved.get("model_input_names") == sorted(expected_inputs)
            and saved.get("uses_fixed_player_statistics") is False
            and saved.get("test_used_during_training") is False
            and saved.get("checkpoint_metric") == "val_outcome_bce",
            "Frozen run input or checkpoint metadata differs")
    if cache is not None:
        require(vocabulary == cache["vocabulary"], "Frozen vocabulary differs from the dataset")
        require(saved.get("input_sha256") == cache["hashes"], "Frozen training inputs differ from the dataset")
    require(isinstance(metrics, dict), "Completion metrics must be an object")
    require(all(metrics.get(key) == config[key] for key in ("experiment_name", "stage", "variant")),
            "Completion experiment metadata differs")
    best, completed = metrics.get("best_epoch"), metrics.get("epochs_completed")
    require(all(isinstance(value, int) and not isinstance(value, bool) for value in (best, completed))
            and 1 <= best <= completed <= config["epochs"], "Invalid frozen checkpoint epoch metadata")
    require(isinstance(metrics.get("test_evaluated"), bool), "Missing final-test completion flag")
    for name in ("train", "dev", *(["test"] if metrics["test_evaluated"] else [])):
        values = metrics.get(name, {}).get("metrics", {}) if isinstance(metrics.get(name), dict) else {}
        require(isinstance(values, dict), f"Invalid {name} completion metrics")
        count, bce = values.get("examples"), values.get("outcome_bce")
        require(isinstance(count, int) and not isinstance(count, bool) and count > 0
                and isinstance(bce, (int, float)) and not isinstance(bce, bool)
                and math.isfinite(bce) and bce >= 0, f"Incomplete or invalid {name} completion metrics")
    return metrics


def _expected_runs(root, directories, config):
    return [(root / policy / specification["experiment_name"] / f"seed_{seed}", directory,
             selected_config(config, specification, seed))
            for policy, directory in directories.items()
            for specification in specifications() for seed in SEEDS]


def fit_policy(root, policy, directory, config, seeds=SEEDS):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    cache = train.load_cache(directory)
    for specification in specifications():
        for seed in seeds:
            config_run = selected_config(config, specification, seed)
            output = root / policy / specification["experiment_name"] / f"seed_{seed}"
            if (output / "metrics.json").is_file():
                _completed_run(output, directory, config_run, cache=cache)
            else:
                print(f"Training {policy}/{specification['experiment_name']}/seed_{seed}", flush=True)
                train.run(directory, output, config_run, cache=cache)


def run(output_dir=DEFAULT_OUTPUT, chronological_data=train.DEFAULT_DATA,
        shuffled_data=DEFAULT_SHUFFLED, config=None, *, parallel=True, evaluate_test=True):
    config = train.validate_config(config)
    root = Path(output_dir).resolve()
    directories = dict(chronological=Path(chronological_data).resolve(), shuffled=Path(shuffled_data).resolve())
    cohort = _matched_cohort(directories)
    if cohort["min_stint_seconds_inclusive"] != 60:
        raise ValueError("Use the fixed 60-second cohort")
    root.mkdir(parents=True, exist_ok=True)
    matrix = dict(config=config, seeds=list(SEEDS), datasets={key: str(value) for key, value in directories.items()},
        cohort=cohort, expected_runs=24, uses_fixed_player_statistics=False,
        test_after_all_checkpoints_frozen=True, evaluate_test=evaluate_test)
    path = root / "matrix.json"
    if path.exists():
        previous = read_json(path)
        comparable = lambda value: {key: item for key, item in value.items() if key != "evaluate_test"}
        if (not isinstance(previous, dict) or not isinstance(previous.get("evaluate_test"), bool)
                or comparable(previous) != comparable(matrix)):
            raise ValueError("Matrix configuration differs")
        # A completed training-only matrix may later open its frozen tests.
        # Once enabled, preserve that declaration on training-only resumes.
        if evaluate_test and not previous["evaluate_test"]:
            write_json(path, matrix)
    else:
        write_json(path, matrix)
    if parallel:
        workers = []
        try:
            for policy in directories:
                log = (root / f"{policy}_training.log").open("a")
                process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.stints_embedding_only.run",
                    "--worker-policy", policy, "--output-dir", str(root)], cwd=train.REPO,
                    stdout=log, stderr=subprocess.STDOUT)
                workers.append((process, log))
            observed = -1
            while any(process.poll() is None for process, _ in workers):
                count = len(list(root.glob("*/*/seed_*/metrics.json")))
                if count != observed:
                    print(f"Completed fits: {count}/24", flush=True)
                    observed = count
                if any(process.poll() not in (None, 0) for process, _ in workers):
                    raise RuntimeError("Embedding-only worker failed; inspect policy log")
                time.sleep(1)
            if any(process.returncode != 0 for process, _ in workers):
                raise RuntimeError("Embedding-only worker failed")
        finally:
            for process, log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for policy, directory in directories.items():
            fit_policy(root, policy, directory, config)
    expected = _expected_runs(root, directories, config)
    expected_paths = {output for output, _, _ in expected}
    observed = {path.parent for path in root.glob("*/*/seed_*/metrics.json")}
    if observed != expected_paths:
        missing = sorted(str(path.relative_to(root)) for path in expected_paths - observed)
        unexpected = sorted(str(path.relative_to(root)) for path in observed - expected_paths)
        raise ValueError(f"Freeze all 24 checkpoints at expected run paths before final test; "
                         f"missing={missing}, unexpected={unexpected}")
    completed = [(output, _completed_run(output, directory, config_run))
                 for output, directory, config_run in expected]
    if evaluate_test:
        for policy, directory in directories.items():
            cache = train.load_cache(directory, training=False)
            for output, metrics in completed:
                if output.parent.parent == root / policy and not metrics["test_evaluated"]:
                    print(f"Final test: {output.relative_to(root)}", flush=True)
                    train.evaluate(output, cache=cache)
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
        matrix = read_json(args.output_dir / "matrix.json")
        fit_policy(args.output_dir, args.worker_policy, matrix["datasets"][args.worker_policy], matrix["config"])
    else:
        result = run(args.output_dir, args.chronological_data, args.shuffled_data, dict(epochs=args.epochs),
                     parallel=not args.sequential, evaluate_test=not args.no_test)
        print({key: value for key, value in result.items() if isinstance(value, (str, int))}, flush=True)


if __name__ == "__main__":
    main()
