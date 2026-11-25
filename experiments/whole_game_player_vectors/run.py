"""Train requested whole-game model and two matched controls on one shuffled split."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_player_vectors_mpl")
from . import train, data


SEEDS = (42, 43, 44)
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/shuffled_507_plus32"
SPECIFICATIONS = (
    dict(experiment_name="combined", alpha=1., identity_disabled=False),
    dict(experiment_name="bce", alpha=0., identity_disabled=False),
    dict(experiment_name="no_identity_combined", alpha=1., identity_disabled=True))


def entries(root, config):
    return [(Path(root)/spec["experiment_name"]/f"seed_{seed}",
             train.validate_config(config | spec | dict(seed=seed))) for spec in SPECIFICATIONS for seed in SEEDS]


def completed(output, directory, config, cache=None):
    for name in ("config.json", "metrics.json", "best.keras", "best_multitask.keras", "vocabulary.json"):
        data.require((output/name).is_file() and (output/name).stat().st_size > 0, f"Incomplete run: {output}/{name}")
    saved, metrics = data.read(output/"config.json"), data.read(output/"metrics.json")
    data.require(all(saved.get(key) == value for key, value in config.items())
        and saved.get("data_dir") == str(directory), "Saved whole-game configuration differs")
    data.require(saved.get("sample_unit") == "game" and saved.get("split_policy") == "random_game_permutation"
        and saved.get("test_used_during_training") is False and saved.get("checkpoint_metric") == "val_outcome_bce",
        "Invalid whole-game completion provenance")
    data.require(isinstance(metrics.get("best_epoch"), int) and isinstance(metrics.get("epochs_completed"), int)
        and 1 <= metrics["best_epoch"] <= metrics["epochs_completed"] <= config["epochs"]
        and isinstance(metrics.get("test_evaluated"), bool), "Invalid completed checkpoint epochs")
    for name in ("train", "dev"):
        data.require(metrics.get(name, {}).get("metrics", {}).get("examples", 0) > 0,
                     "Incomplete training metrics")
    if cache is not None:
        data.require(saved.get("input_sha256") == cache["hashes"]
            and data.read(output/"vocabulary.json") == cache["vocabulary"], "Prepared training data or vocabulary changed")
    return metrics


def fit_group(root, directory, config, group):
    cache = data.load_cache(directory)
    for output, values in entries(root, config):
        if values["experiment_name"] != group:
            continue
        if (output/"metrics.json").is_file():
            completed(output, directory, values, cache)
        else:
            print(f"Training {output.relative_to(root)}", flush=True)
            train.run(directory, output, values, cache=cache)


def freeze(root, directory, config):
    expected = entries(root, config)
    data.require({path.parent for path in root.glob("*/seed_*/metrics.json")} == {p for p, _ in expected},
                 "Freeze exactly all nine expected runs before testing")
    initial, multitask, result = {}, {}, []
    for output, values in expected:
        metrics = completed(output, directory, values)
        saved = data.read(output/"config.json")
        for seen, field in ((initial, "initial_weight_sha256"), (multitask, "initial_multitask_sha256")):
            data.require(isinstance(saved.get(field), str)
                and seen.setdefault(values["seed"], saved[field]) == saved[field], "Matched initial weights differ")
        result.append((output, metrics))
    # Persist checkpoint hashes before final test outcomes are loaded.
    frozen = {str(output/name): data.file_hash(output/name) for output, _ in result
              for name in ("best.keras", "best_multitask.keras", "config.json", "vocabulary.json")}
    marker = root/"frozen_models.json"
    if marker.exists():
        data.require(data.read(marker)["files_sha256"] == frozen, "A frozen model changed")
    else:
        train.base.write_json(marker, dict(runs=len(result), files_sha256=frozen,
                                         selection="dev outcome BCE; models locked before test"))
    return result


def run(output_dir=DEFAULT_OUTPUT, data_dir=data.DEFAULT_DATA, config=None, *, parallel=True, evaluate_test=True):
    root, directory = Path(output_dir).resolve(), Path(data_dir).resolve()
    config = train.validate_config(config)
    split = data.read(directory/"split_manifest.json")
    data.require(split.get("protocol") == "random_game_permutation", "Use shuffled whole-game data")
    matrix = dict(config=config, seeds=list(SEEDS), specifications=list(SPECIFICATIONS), expected_runs=9,
        data_dir=str(directory), split_seed=split["seed"], split_counts=split["split_game_counts"],
        split_sha256=data.file_hash(directory/"split_manifest.json"), test_requested=evaluate_test,
        same_game_partition_across_training_seeds=True, all_models_frozen_before_test=True)
    root.mkdir(parents=True, exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        before = data.read(path)
        data.require({k:v for k,v in matrix.items() if k != "test_requested"} == {
                     k:v for k,v in before.items() if k != "test_requested"}, "Matrix configuration differs")
        matrix["test_requested"] = bool(before.get("test_requested") or evaluate_test)
    train.base.write_json(path, matrix)
    if parallel:
        workers = []
        try:
            for spec in SPECIFICATIONS:
                name = spec["experiment_name"]
                log = (root/f"{name}_training.log").open("a")
                process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.whole_game_player_vectors.run",
                    "--worker", name, "--output-dir", str(root)], cwd=train.REPO,
                    stdout=log, stderr=subprocess.STDOUT)
                workers.append((process, log))
            previous = -1
            while any(p.poll() is None for p, _ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count != previous:
                    print(f"Completed fits: {count}/9", flush=True)
                    previous = count
                if any(p.poll() not in (0, None) for p, _ in workers):
                    raise RuntimeError("Whole-game worker failed; inspect its training log")
                time.sleep(1)
            data.require(all(p.returncode == 0 for p, _ in workers), "Whole-game worker failed")
        finally:
            for process, log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for spec in SPECIFICATIONS:
            fit_group(root, directory, config, spec["experiment_name"])
    rows = freeze(root, directory, config)
    pending = [output for output, metrics in rows if not metrics["test_evaluated"]]
    if evaluate_test and pending:
        cache = data.load_cache(directory, training=False)
        for output in pending:
            print(f"Final test: {output.relative_to(root)}", flush=True)
            train.evaluate(output, cache=cache)
        freeze(root, directory, config)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=data.DEFAULT_DATA)
    parser.add_argument("--worker", choices=[s["experiment_name"] for s in SPECIFICATIONS])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()
    if args.worker:
        manifest = data.read(args.output_dir/"matrix.json")
        fit_group(args.output_dir.resolve(), Path(manifest["data_dir"]), manifest["config"], args.worker)
    else:
        result = run(args.output_dir, args.data_dir, dict(epochs=args.epochs),
                     parallel=not args.sequential, evaluate_test=not args.no_test)
        print({k:v for k,v in result.items() if isinstance(v, (str, int))})


if __name__ == "__main__":
    main()
