"""Refit a 32-profile stint model under random and chronological game splits.

Every encoder, prototype dictionary and scorer is trained under its own new
split. All thirty selected checkpoints are frozen before any test inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

import torch

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_vector_quantized import train as vq
from experiments.stints_team_type_pooling import data as team_data, train as team


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "outputs/game_split_comparison"
POLICIES = ("random_game", "chronological_game")
SEEDS = (42, 43, 44)
STAGES = ("continuous", "vq32", *team.MODES)
DEFAULTS = dict(epochs=100, batch_size=256, learning_rate=.001, patience=12,
                min_delta=.0001, threads=2)


def configuration(values=None):
    values = dict(values or {})
    if set(values) - set(DEFAULTS):
        raise ValueError("Unknown game-split training setting")
    result = DEFAULTS | values
    # Reuse each trainer's validation rather than defining a different optimizer.
    vq.configuration(result)
    team.configuration(result)
    return result


def training_configs(config, seed):
    continuous = config | dict(seed=seed, dropout=0., l2=.001, device="cpu",
        model_config=dict(feature_count=507, encoder_hidden_dim=64,
                          embedding_dim=32, head_hidden_dims=[64, 32]))
    base.validate_config(continuous)
    return dict(continuous=continuous,
        vq32=vq.configuration(config | dict(seed=seed)),
        **{mode: team.configuration(config | dict(seed=seed, pooling=mode))
           for mode in team.MODES})


def jobs(root, seeds=SEEDS):
    return [(policy, seed, Path(root)/policy/f"seed_{seed}")
            for policy in POLICIES for seed in seeds]


def entries(root, seeds=SEEDS):
    return [(policy, seed, stage, directory/stage)
            for policy, seed, directory in jobs(root, seeds) for stage in STAGES]


def code_hashes():
    paths = [Path(__file__), HERE/"prepare.py", HERE/"verify.py", Path(base.__file__),
             Path(vq.__file__), Path(team.__file__), Path(team_data.__file__)]
    paths += [base.ROOT/"network.py", vq.EXPERIMENT/"model.py", team.EXPERIMENT/"model.py"]
    paths += [base.ROOT/"prepare.py", HERE.parents[1]/"project/data_pipeline/features.py",
              HERE.parent/"stints_vq_pooling/train.py"]
    return {str(path.resolve()): base.digest(path) for path in paths}


def verify_data(directory, seeds=SEEDS):
    from .verify import verify
    report = verify(directory)
    if (report.get("status") != "passed" or report.get("feature_count") != 507
            or report.get("feature_timing") != "previous_season_regular_season"):
        raise ValueError("Require verified, previous-season 507-feature game-split data")
    for policy in POLICIES:
        for seed in seeds:
            if str(seed) not in report["policies"][policy]["seeds"]:
                raise ValueError("A requested policy/seed is absent from verified data")
            data_dir = Path(directory)/policy/f"seed_{seed}"
            _, manifest, _ = base.load_profiles(data_dir)
            if manifest.get("feature_timing") != "previous_season_regular_season":
                raise ValueError("Same-season statistics cannot enter this comparison")
    return report


def _context(policy, seed):
    return dict(split_policy=policy, initialization_seed=seed,
        split_seed=seed if policy == "random_game" else None,
        sample_unit="stint", split_unit="whole_game",
        feature_timing="previous_season_regular_season",
        fresh_chain_under_new_partition=True, uses_legacy_checkpoints=False)


def _stamp(output, policy, seed, *, continuous_parent=None):
    record = base.read_json(output/"config.json")
    record["game_split_experiment"] = _context(policy, seed)
    if continuous_parent is not None:
        record["parent_selection"] = (
            "fresh continuous 507-feature model of the same policy/seed; "
            "fixed dropout=0 and matrix L2=0.001, checkpoint selected by own dev BCE")
        record["parent_checkpoint"] = str(continuous_parent/"best.pt")
    base.write_json(output/"config.json", record)


def _check_completed(directory, output, expected, policy, seed, *, parent=None):
    record = base.read_json(output/"config.json")
    measured = base.read_json(output/"metrics.json")
    if (record["training"] != expected or record["input_sha256"] != base.provenance(directory)
            or record.get("game_split_experiment") != _context(policy, seed)
            or record.get("checkpoint_metric") != "dev_bce"
            or record.get("test_used_during_training") is not False
            or not isinstance(measured.get("best_epoch"), int)
            or not isinstance(measured.get("test_evaluated"), bool)
            or not (output/"best.pt").is_file()):
        raise ValueError(f"Completed fit differs from requested game-split experiment: {output}")
    if parent is not None and record.get("parent_checkpoint_sha256") != base.digest(parent/"best.pt"):
        raise ValueError("A completed fit's parent checkpoint changed")
    if output.name in team.MODES:
        cache = team_data.load_cache(directory)
        if (record["team_identity_sha256"] != cache["team_identity_sha256"]
                or base.read_json(output/"team_vocabulary.json") != cache["team_vocabulary"]):
            raise ValueError("Completed team-pooling identities changed")
    return record


def fit_chain(root, directory, policy, seed, config):
    if policy not in POLICIES:
        raise ValueError("Unknown whole-game split policy")
    data_dir = Path(directory)/policy/f"seed_{seed}"
    chain = Path(root)/policy/f"seed_{seed}"
    configs = training_configs(config, seed)
    for stage in STAGES:
        output = chain/stage
        parent = chain/("continuous" if stage == "vq32" else "vq32") if stage != "continuous" else None
        if (output/"metrics.json").is_file():
            _check_completed(data_dir, output, configs[stage], policy, seed, parent=parent)
            continue
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Incomplete fit exists; preserve it and select a fresh output root: {output}")
        print(f"Training {policy}/seed_{seed}/{stage}", flush=True)
        if stage == "continuous":
            base.run(data_dir, output, configs[stage])
        elif stage == "vq32":
            vq.run(data_dir, output, parent, configs[stage])
        else:
            team.run(data_dir, output, parent, configs[stage])
        _stamp(output, policy, seed, continuous_parent=parent if stage == "vq32" else None)
        _check_completed(data_dir, output, configs[stage], policy, seed, parent=parent)


def freeze(root, directory, config, seeds=SEEDS):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    expected = entries(root, seeds)
    completed = {path.parent for path in root.glob("*/seed_*/*/metrics.json")}
    if completed != {path for _, _, _, path in expected}:
        raise ValueError(f"Complete all {len(expected)} fits before test evaluation")
    matrix = base.read_json(root/"matrix.json")
    if (matrix["config"] != config or matrix["data_dir"] != str(directory)
            or matrix["seeds"] != list(seeds) or matrix["policies"] != list(POLICIES)):
        raise ValueError("Frozen matrix does not match the requested experiment")
    if matrix["code_sha256"] != code_hashes():
        raise ValueError("Training or data-verification source code changed during the experiment")
    files = dict(matrix["data_sha256"])
    for name, expected_hash in files.items():
        if base.digest(name) != expected_hash:
            raise ValueError("Verified input data changed before test evaluation")
    for policy, seed, stage, output in expected:
        data_dir = directory/policy/f"seed_{seed}"
        parent = output.parent/("continuous" if stage == "vq32" else "vq32") if stage != "continuous" else None
        _check_completed(data_dir, output, training_configs(config, seed)[stage], policy, seed, parent=parent)
        for name in ("best.pt", "config.json"):
            files[str(output/name)] = base.digest(output/name)
        if stage in team.MODES:
            files[str(output/"team_vocabulary.json")] = base.digest(output/"team_vocabulary.json")
        # Lock held-out data as well, without running inference or selection on it.
        for name in ("profiles.npy", "feature_manifest.json", "preprocessing.json", "train.npz", "dev.npz", "test.npz",
                     "split_assignments.parquet", "summary.json"):
            files[str(data_dir/name)] = base.digest(data_dir/name)
        identity = directory/policy/"stints_audit.parquet"
        files[str(identity)] = base.digest(identity)
    for name in ("matrix.json", "dev_selection.json"):
        files[str(root/name)] = base.digest(root/name)
    lock = dict(runs=len(expected), policies=list(POLICIES), seeds=list(seeds), stages=list(STAGES),
        files_sha256=files, code_sha256=code_hashes(), selection="per-fit dev BCE; no test-based selection",
        all_models_frozen_before_test=True)
    path = root/"frozen_models.json"
    if path.exists():
        previous = base.read_json(path)
        if {key: value for key, value in previous.items() if key != "frozen_at_utc"} != lock:
            raise ValueError("Frozen whole-game comparison changed")
    else:
        metrics = [base.read_json(path/"metrics.json") for _, _, _, path in expected]
        if any(item["test_evaluated"] for item in metrics):
            raise ValueError("Test evaluation occurred before the global freeze")
        lock["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        base.write_json(path, lock)
    return base.read_json(path)


def dev_selection(root, seeds=SEEDS):
    selection = dict(metric="mean dev BCE", candidates=list(team.MODES),
                     test_used_for_selection=False, policies={})
    for policy in POLICIES:
        ranking = []
        for stage in team.MODES:
            values = [base.read_json(Path(root)/policy/f"seed_{seed}"/stage/"metrics.json")["dev"]["model"]["bce"]
                      for seed in seeds]
            ranking.append(dict(stage=stage, dev_bce_mean=sum(values)/len(values)))
        ranking.sort(key=lambda item: (item["dev_bce_mean"], item["stage"]))
        selection["policies"][policy] = dict(selected_stage=ranking[0]["stage"], ranking=ranking)
    path = Path(root)/"dev_selection.json"
    if path.exists() and base.read_json(path) != selection:
        raise ValueError("Frozen dev selection changed")
    if not path.exists():
        base.write_json(path, selection)
    return selection


def evaluate_all(root, directory, config, seeds=SEEDS):
    # This is deliberately a global barrier, not a per-policy or per-seed barrier.
    freeze(root, directory, config, seeds)
    torch.set_num_threads(config["threads"])
    for policy, seed, stage, output in entries(root, seeds):
        measured = base.read_json(output/"metrics.json")
        if measured["test_evaluated"]:
            continue
        data_dir = Path(directory)/policy/f"seed_{seed}"
        if stage == "continuous":
            result = base.evaluate_test(data_dir, output)
            base.write_json(output/"metrics.json", measured | dict(test_evaluated=True, test=result))
        elif stage == "vq32":
            vq.evaluate_test(data_dir, output)
        else:
            team.evaluate_test(data_dir, output)
    freeze(root, directory, config, seeds)


def _parallel_fit(root, count):
    matrix = base.read_json(Path(root)/"matrix.json")
    pending = jobs(root, matrix["seeds"])
    running = []
    try:
        while pending or running:
            while pending and len(running) < count:
                policy, seed, _ = pending.pop(0)
                log = (Path(root)/f"{policy}_seed_{seed}_training.log").open("a")
                process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.stints_game_split_vq32.run",
                    "--output-dir", str(root), "--worker", policy, str(seed)],
                    cwd=HERE.parents[1], stdout=log, stderr=subprocess.STDOUT)
                running.append((process, log, policy, seed))
            survivors = []
            for process, log, policy, seed in running:
                result = process.poll()
                if result is None:
                    survivors.append((process, log, policy, seed))
                else:
                    log.close()
                    if result:
                        raise RuntimeError(f"Worker failed: {policy}/seed_{seed}; inspect its training log")
                    print(f"Completed chain: {policy}/seed_{seed}", flush=True)
            running = survivors
            if running:
                time.sleep(1)
    finally:
        for process, log, _, _ in running:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()


def run(output_dir=OUTPUT, data_dir=DATA, config=None, *, workers=3, evaluate_test=True, seeds=SEEDS):
    root, directory = Path(output_dir).resolve(), Path(data_dir).resolve()
    config, seeds = configuration(config), tuple(seeds)
    if (not seeds or len(seeds) != len(set(seeds)) or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)
            or isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 3):
        raise ValueError("Require distinct nonnegative seeds and one to three workers")
    if root == directory or root.is_relative_to(directory) or directory.is_relative_to(root):
        raise ValueError("Keep model outputs separate from prepared inputs")
    audit = verify_data(directory, seeds)
    matrix = dict(config=config, policies=list(POLICIES), seeds=list(seeds), stages=list(STAGES),
        expected_runs=len(POLICIES)*len(seeds)*len(STAGES), data_dir=str(directory),
        split_unit="whole_game", feature_timing="previous_season_regular_season", profile_count=32,
        profile_width=32, source_stints=audit["source_stints"], games=audit.get("games", audit.get("source_games")),
        preprocessing_fitted_on_train_only=True, legacy_checkpoints_used=False, code_sha256=code_hashes(),
        data_sha256=audit["files_sha256"])
    root.mkdir(parents=True, exist_ok=True)
    path = root/"matrix.json"
    if path.exists() and base.read_json(path) != matrix:
        raise ValueError("Existing whole-game comparison settings or code differ")
    if not path.exists():
        base.write_json(path, matrix)
    base.write_json(root/"data_verification.json", audit)
    if workers == 1:
        for policy, seed, _ in jobs(root, seeds):
            fit_chain(root, directory, policy, seed, config)
    else:
        _parallel_fit(root, workers)
    dev_selection(root, seeds)
    freeze(root, directory, config, seeds)
    if evaluate_test:
        evaluate_all(root, directory, config, seeds)
    if (HERE/"report.py").exists():
        from .report import run as report
        return report(root)
    return dict(output_dir=str(root), completed_fits=matrix["expected_runs"], test_evaluated=evaluate_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--worker", nargs=2, metavar=("POLICY", "SEED"))
    args = parser.parse_args()
    if args.worker:
        policy, seed = args.worker[0], int(args.worker[1])
        matrix = base.read_json(args.output_dir/"matrix.json")
        if policy not in matrix["policies"] or seed not in matrix["seeds"]:
            raise ValueError("Worker is absent from the frozen experiment matrix")
        fit_chain(args.output_dir.resolve(), Path(matrix["data_dir"]), policy, seed, matrix["config"])
    else:
        result = run(args.output_dir, args.data_dir, dict(epochs=args.epochs), workers=args.workers,
                     evaluate_test=not args.no_test, seeds=args.seeds)
        print({key: value for key, value in result.items() if isinstance(value, (str, int, bool))})


if __name__ == "__main__":
    main()
