"""Twelve BCE-only whole-game fits with matched minutes and a fixed split."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_attention128_mpl")
from . import train
from experiments.whole_game_player_vectors import data


SEEDS = (42, 43, 44)
DEFAULT_OUTPUT = train.EXPERIMENT/"outputs/shuffled_bce_128"
SPECIFICATIONS = (
    dict(experiment_name="mlp_32", architecture="mlp", player_embedding_dim=32),
    dict(experiment_name="mlp_128", architecture="mlp", player_embedding_dim=128),
    dict(experiment_name="set_128", architecture="set", player_embedding_dim=128),
    dict(experiment_name="cross_128", architecture="cross", player_embedding_dim=128))


def entries(root, config):
    return [(Path(root)/spec["experiment_name"]/f"seed_{seed}", train.validate_config(config | dict(
        experiment_name=spec["experiment_name"], seed=seed, model_config=config["model_config"] | {
            key:spec[key] for key in ("architecture", "player_embedding_dim")}))) for spec in SPECIFICATIONS for seed in SEEDS]


def completed(output, directory, config, cache=None):
    for name in ("config.json", "metrics.json", "best.keras", "vocabulary.json"):
        data.require((output/name).is_file() and (output/name).stat().st_size > 0, f"Incomplete run: {output}/{name}")
    saved, metrics = data.read(output/"config.json"), data.read(output/"metrics.json")
    data.require(all(saved.get(k) == v for k,v in config.items()) and saved.get("data_dir") == str(directory),
                 "Saved BCE-only run configuration differs")
    data.require(saved.get("loss") == "binary_crossentropy" and saved.get("auxiliary_losses") == []
        and saved.get("test_used_during_training") is False and saved.get("minute_share_input") is True,
        "BCE/minute provenance differs")
    data.require(isinstance(metrics.get("best_epoch"), int) and isinstance(metrics.get("epochs_completed"), int)
        and 1 <= metrics["best_epoch"] <= metrics["epochs_completed"] <= config["epochs"]
        and isinstance(metrics.get("test_evaluated"), bool), "Invalid completion epochs")
    for name in ("train", "dev"):
        data.require(metrics.get(name, {}).get("metrics", {}).get("examples", 0) > 0, "Missing fitted split metrics")
    if cache is not None:
        data.require(saved.get("input_sha256") == cache["hashes"]
            and data.read(output/"vocabulary.json") == cache["vocabulary"], "Prepared inputs or vocabulary changed")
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
    data.require({p.parent for p in root.glob("*/seed_*/metrics.json")} == {p for p,_ in expected},
                 "Freeze all 12 expected fits before reading test outcomes")
    common, rows = {}, []
    for output, values in expected:
        metrics = completed(output, directory, values)
        saved = data.read(output/"config.json")
        if values["model_config"]["player_embedding_dim"] == 128:
            data.require(isinstance(saved.get("initial_components"), dict)
                and common.setdefault(values["seed"], saved["initial_components"]) == saved["initial_components"],
                "128D shared embedding/encoder/head initialization differs")
        rows.append((output, metrics))
    hashes = {str(output/name):data.file_hash(output/name) for output,_ in rows
              for name in ("best.keras", "config.json", "vocabulary.json")}
    path = root/"frozen_models.json"
    if path.exists():
        data.require(data.read(path)["files_sha256"] == hashes, "Frozen model artifacts changed")
    else:
        train.base.write_json(path, dict(runs=len(rows), files_sha256=hashes, selected_on="dev outcome BCE"))
    return rows


def run(output_dir=DEFAULT_OUTPUT, data_dir=data.DEFAULT_DATA, config=None, *, parallel=True, evaluate_test=True):
    root, directory = Path(output_dir).resolve(), Path(data_dir).resolve()
    config = train.validate_config(config)
    split = data.read(directory/"split_manifest.json")
    data.require(split.get("protocol") == "random_game_permutation", "Use shuffled whole-game data")
    matrix = dict(config=config, specifications=list(SPECIFICATIONS), seeds=list(SEEDS), expected_runs=12,
        data_dir=str(directory), split_seed=split["seed"], split_counts=split["split_game_counts"],
        split_sha256=data.file_hash(directory/"split_manifest.json"), test_requested=evaluate_test,
        all_models_frozen_before_test=True, actual_minutes_in_inputs_attention_pooling=True)
    root.mkdir(parents=True, exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        old = data.read(path)
        data.require({k:v for k,v in matrix.items() if k != "test_requested"} == {
            k:v for k,v in old.items() if k != "test_requested"}, "Existing matrix configuration differs")
        matrix["test_requested"] = bool(old.get("test_requested") or evaluate_test)
    train.base.write_json(path, matrix)
    if parallel:
        workers = []
        try:
            for spec in SPECIFICATIONS:
                group = spec["experiment_name"]
                log = (root/f"{group}_training.log").open("a")
                process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.whole_game_attention128.run",
                    "--worker", group, "--output-dir", str(root)], cwd=train.REPO,
                    stdout=log, stderr=subprocess.STDOUT)
                workers.append((process, log))
            seen = -1
            while any(p.poll() is None for p,_ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count != seen:
                    print(f"Completed fits: {count}/12", flush=True)
                    seen = count
                if any(p.poll() not in (0, None) for p,_ in workers):
                    raise RuntimeError("Attention worker failed; inspect its log")
                time.sleep(1)
            data.require(all(p.returncode == 0 for p,_ in workers), "Attention worker failed")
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
    pending = [output for output,metrics in rows if not metrics["test_evaluated"]]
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
