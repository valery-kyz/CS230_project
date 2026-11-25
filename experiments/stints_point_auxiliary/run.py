"""Thirty matched fits: shuffled-only BCE control and three point auxiliaries."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_embedding_only.run import _completed_run
from experiments.stints_outcome_labels.train import read_json, write_json
from . import train


SEEDS = (42, 43, 44)
ALPHAS = (.01, .1, 1.)
GROUPS = ("baseline", "home", "away", "combined")
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/shuffled_min60"


def specifications():
    return [dict(experiment_name="baseline", auxiliary_target="baseline", alpha=0.)] + [
        dict(experiment_name=f"{mode}_a{str(alpha).replace('.', 'p')}", auxiliary_target=mode, alpha=alpha)
        for mode in GROUPS[1:] for alpha in ALPHAS]


def entries(root, config):
    return [(Path(root)/"shuffled"/spec["experiment_name"]/f"seed_{seed}",
             train.validate_config(config | spec | dict(seed=seed)))
            for spec in specifications() for seed in SEEDS]


def validate_completed(output, directory, config, cache=None):
    metrics = _completed_run(output, directory, config, cache=cache)
    path = Path(output) / "best_multitask.keras"
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Frozen auxiliary checkpoint is missing")
    return metrics


def fit_group(root, directory, config, group):
    cache = train.load_cache(directory)
    for output, values in entries(root, config):
        if values["auxiliary_target"] != group:
            continue
        if (output / "metrics.json").exists():
            validate_completed(output, directory, values, cache)
        else:
            print(f"Training {output.relative_to(root)}", flush=True)
            train.run(directory, output, values, cache=cache)


def freeze_matrix(root, directory, config):
    expected = entries(root, config)
    paths = {output for output, _ in expected}
    observed = {path.parent for path in Path(root).glob("*/*/seed_*/metrics.json")}
    if paths != observed:
        raise ValueError("Freeze exactly all 30 expected runs before reading final test outcomes")
    rows, initial, full_initial = [], {}, {}
    for output, values in expected:
        metrics = validate_completed(output, directory, values)
        saved = read_json(output / "config.json")
        seed = values["seed"]
        for seen, key in ((initial, "initial_weight_sha256"), (full_initial, "initial_multitask_sha256")):
            if not isinstance(saved.get(key), str) or seen.setdefault(seed, saved[key]) != saved[key]:
                raise ValueError("All target/weight variants must share their seed-specific initial weights")
        rows.append((output, metrics))
    return rows


def run(output_dir=DEFAULT_OUTPUT, data_dir=train.DEFAULT_DATA, config=None, *, parallel=True, evaluate_test=True):
    root, directory = Path(output_dir).resolve(), Path(data_dir).resolve()
    config = train.validate_config(config)
    summary = read_json(directory / "summary.json")
    if summary.get("split_policy") not in {"random_stint_once", "random_stint_once_subset"}:
        raise ValueError("Only shuffled partitions are authorized for this matrix")
    matrix = dict(config=config, seeds=list(SEEDS), auxiliary_weights=list(ALPHAS),
        specifications=specifications(), data_dir=str(directory), expected_runs=30,
        split_policy=summary["split_policy"], split_manifest_id=summary.get("split_manifest_id"),
        test_after_all_checkpoints_frozen=True, test_requested=evaluate_test)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "matrix.json"
    if path.exists():
        old = read_json(path)
        if {k: v for k, v in old.items() if k != "test_requested"} != {
                k: v for k, v in matrix.items() if k != "test_requested"}:
            raise ValueError("Existing matrix configuration differs")
        matrix["test_requested"] = bool(old.get("test_requested") or evaluate_test)
    write_json(path, matrix)
    # Three short control fits precede the workers. Each worker then fits only
    # one auxiliary family and shares a single metadata-only train/dev cache.
    fit_group(root, directory, config, "baseline")
    if parallel:
        workers = []
        try:
            for group in GROUPS[1:]:
                log = (root / f"{group}_training.log").open("a")
                process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.stints_point_auxiliary.run",
                    "--worker-group", group, "--output-dir", str(root)], cwd=train.REPO,
                    stdout=log, stderr=subprocess.STDOUT)
                workers.append((process, log))
            observed = -1
            while any(process.poll() is None for process, _ in workers):
                count = len(list(root.glob("*/*/seed_*/metrics.json")))
                if count != observed:
                    print(f"Completed fits: {count}/30", flush=True)
                    observed = count
                if any(process.poll() not in (None, 0) for process, _ in workers):
                    raise RuntimeError("Point-auxiliary worker failed; inspect its log")
                time.sleep(1)
            if any(process.returncode != 0 for process, _ in workers):
                raise RuntimeError("Point-auxiliary worker failed")
        finally:
            for process, log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for group in GROUPS[1:]:
            fit_group(root, directory, config, group)
    completed = freeze_matrix(root, directory, config)
    if evaluate_test:
        cache = train.load_cache(directory, training=False)
        for output, metrics in completed:
            if not metrics["test_evaluated"]:
                print(f"Final test: {output.relative_to(root)}", flush=True)
                train.evaluate(output, cache=cache)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=train.DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worker-group", choices=GROUPS[1:])
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()
    if args.worker_group:
        matrix = read_json(args.output_dir / "matrix.json")
        fit_group(args.output_dir.resolve(), Path(matrix["data_dir"]), matrix["config"], args.worker_group)
    else:
        result = run(args.output_dir, args.data_dir, dict(epochs=args.epochs, threads=args.threads),
                     parallel=not args.sequential, evaluate_test=not args.no_test)
        print({key: value for key, value in result.items() if isinstance(value, (str, int))}, flush=True)


if __name__ == "__main__":
    main()
