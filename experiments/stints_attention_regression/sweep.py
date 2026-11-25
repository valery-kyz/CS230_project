"""Run a resumable sequential grid, ranking runs by unweighted dev MSE only.

This module uses only the standard library. Every fit gets a fresh training
subprocess, so TensorFlow and loaded player tensors are released between runs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA_DIR = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2"
INPUT_FILES = ("train.npz", "dev.npz", "train_audit.parquet", "dev_audit.parquet",
               "summary.json", "feature_manifest.json", "preprocessing.json")
TRAINING_FILES = ("__init__.py", "attention_block.py", "cross_attention.py", "data.py", "home_advantage.py",
                  "losses.py", "model.py", "player_encoder.py", "player_readout.py", "self_attention.py",
                  "starting_context.py", "train.py", "trainer.py")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_snapshot(directory):
    """Hash the exact training/dev inputs; never open a test partition."""
    directory = Path(directory)
    return {name: _file_digest(directory / name) for name in INPUT_FILES}


def _normalise_config(base_config):
    defaults = _read(EXPERIMENT / "config.json")
    if set(base_config) - set(defaults):
        raise ValueError(f"Unknown training options: {sorted(set(base_config) - set(defaults))}")
    config = copy.deepcopy(defaults | base_config)
    for key in ("model_config", "loss_config"):
        if set(base_config.get(key, {})) - set(defaults[key]):
            raise ValueError(f"Unknown {key} options")
        config[key] = defaults[key] | base_config.get(key, {})
    for key in ("epochs", "batch_size", "patience", "threads"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not math.isfinite(config["min_delta"]) or config["min_delta"] < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    return config


def _grid_values(values, name, *, minimum=0, maximum=None, integral=False, strict_minimum=False):
    values = list(values)
    if not values:
        raise ValueError(f"{name} must not be empty")
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or (integral and not isinstance(value, int))
                or (value <= minimum if strict_minimum else value < minimum)
                or (maximum is not None and value > maximum)):
            raise ValueError(f"Invalid {name}: {value}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate values")
    return values


def _label(value):
    return str(value) if isinstance(value, int) else format(value, ".12g").replace(".", "p").replace("-", "m")


def build_plan(data_dir, base_config, grid=None):
    """Build a deterministic plan from a base config and optional grid lists."""
    data_dir = Path(data_dir).resolve()
    config = _normalise_config(base_config)
    grid = dict(grid or {})
    allowed = {"short_stint_weights", "garbage_time_weights", "dropouts", "learning_rates", "seeds"}
    if set(grid) - allowed:
        raise ValueError(f"Unknown grid options: {sorted(set(grid) - allowed)}")
    values = {
        "short_stint_weights": _grid_values(grid.get("short_stint_weights", [1., .8, .5]),
                                            "short_stint_weights", maximum=1, strict_minimum=True),
        "garbage_time_weights": _grid_values(grid.get("garbage_time_weights", [1., .8, .5]),
                                             "garbage_time_weights", maximum=1, strict_minimum=True),
        "dropouts": _grid_values(grid.get("dropouts", [config["model_config"]["dropout"]]), "dropouts"),
        "learning_rates": _grid_values(grid.get("learning_rates", [config["learning_rate"]]),
                                       "learning_rates", strict_minimum=True),
        "seeds": _grid_values(grid.get("seeds", [config["seed"]]), "seeds", integral=True),
    }
    if any(value >= 1 for value in values["dropouts"]):
        raise ValueError("dropouts must be less than one")
    summary = _read(data_dir / "summary.json")
    if summary.get("stint_policy") != "all" or summary.get("excluded_stints", 0) != 0:
        raise ValueError("Require an all-stints dataset with no exclusions")
    runs = []
    for alpha, beta, dropout, learning_rate, seed in itertools.product(*values.values()):
        current = copy.deepcopy(config)
        current["loss_config"].update(short_stint_weight=alpha, garbage_time_weight=beta)
        current["model_config"]["dropout"] = dropout
        current.update(learning_rate=learning_rate, seed=seed)
        run_id = (f"short_{_label(alpha)}_garbage_{_label(beta)}_dropout_{_label(dropout)}"
                  f"_lr_{_label(learning_rate)}_seed_{seed}")
        runs.append(dict(run_id=run_id, config=current, config_sha256=_json_digest(current)))
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError("Grid values produce colliding run names; use fewer significant digits")
    return dict(version=1, data_dir=str(data_dir), base_config_sha256=_json_digest(config), grid=values,
                selection_metric="unweighted dev MSE", test_evaluated=False,
                input_sha256=input_snapshot(data_dir),
                source_sha256={name: _file_digest(EXPERIMENT / name) for name in TRAINING_FILES},
                runs=runs)


@contextmanager
def _sweep_lock(output):
    with (output / "sweep.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another runner holds this sweep lock") from error
        yield


def _completed_run(directory, run, plan):
    """Return a compatible complete result, or None for an incomplete attempt."""
    if not all((directory / name).is_file() for name in ("config.json", "metrics.json", "best.keras")):
        return None
    try:
        saved, metrics = _read(directory / "config.json"), _read(directory / "metrics.json")
    except json.JSONDecodeError:
        # A killed process may leave a partial JSON write; preserve and retry it.
        return None
    if any(saved.get(key) != value for key, value in run["config"].items()):
        raise ValueError(f"Completed run configuration differs from the plan: {directory}")
    if (saved.get("data_dir") != plan["data_dir"] or saved.get("input_sha256") != plan["input_sha256"]
            or saved.get("objective") != "point_difference"):
        raise ValueError(f"Completed run data or objective differs from the plan: {directory}")
    if metrics.get("test_evaluated") is not False or metrics.get("checkpoint_metric") != "val_mse":
        raise ValueError(f"Completed run must select checkpoints by dev MSE only: {directory}")
    if not isinstance(metrics.get("best_epoch"), int) or metrics["best_epoch"] < 1:
        raise ValueError(f"Completed run has an invalid selected epoch: {directory}")
    for split in ("train", "dev"):
        for kind in ("model", "constant_baseline"):
            measured = metrics.get(split, {}).get(kind, {})
            if any(not isinstance(measured.get(key), (int, float)) or not math.isfinite(measured[key])
                   or measured[key] < 0 for key in ("mse", "rmse", "mae", "weighted_mse")):
                raise ValueError(f"Completed run has invalid {split} {kind} metrics: {directory}")
    return metrics


def _attempt_paths(output, run_id, attempt):
    suffix = "" if attempt == 1 else f"_attempt{attempt}"
    name = run_id + suffix
    return output / "runs" / name, output / "logs" / f"{name}.log"


def _find_completed(output, run, plan):
    # Include outputs from a separately launched baseline, before status existed.
    candidates = [output / "runs" / run["run_id"]]
    candidates.extend(sorted((output / "runs").glob(run["run_id"] + "_attempt[0-9]*")))
    for directory in candidates:
        metrics = _completed_run(directory, run, plan)
        if metrics is not None:
            return directory, metrics
    return None


def _report_row(run, record):
    metrics = record["metrics"]
    train, dev = metrics["train"], metrics["dev"]
    config = run["config"]
    return dict(run_id=run["run_id"], output_dir=record["output_dir"],
                short_stint_weight=config["loss_config"]["short_stint_weight"],
                garbage_time_weight=config["loss_config"]["garbage_time_weight"],
                dropout=config["model_config"]["dropout"], learning_rate=config["learning_rate"], seed=config["seed"],
                best_epoch=metrics["best_epoch"], train_mse=train["model"]["mse"],
                dev_mse=dev["model"]["mse"], dev_rmse=dev["model"]["rmse"], dev_mae=dev["model"]["mae"],
                dev_weighted_mse=dev["model"]["weighted_mse"],
                train_baseline_mse=train["constant_baseline"]["mse"],
                dev_baseline_mse=dev["constant_baseline"]["mse"],
                train_mse_minus_baseline=train["model"]["mse"] - train["constant_baseline"]["mse"],
                dev_mse_minus_baseline=dev["model"]["mse"] - dev["constant_baseline"]["mse"])


def _write_reports(output, plan, status):
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _write(output / "status.json", status)
    rows = [_report_row(run, status["runs"][run["run_id"]]) for run in plan["runs"]
            if status["runs"][run["run_id"]]["status"] == "completed"]
    rows.sort(key=lambda row: (row["dev_mse"], row["run_id"]))
    if rows:
        path = output / "leaderboard.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ("short_stint_weight", "garbage_time_weight", "dropout", "learning_rate"))
        groups.setdefault(key, []).append(row)
    rankings = []
    for key, group in groups.items():
        if len(group) != len(plan["grid"]["seeds"]):
            continue
        rankings.append(dict(zip(("short_stint_weight", "garbage_time_weight", "dropout", "learning_rate"), key))
                        | dict(runs=len(group), dev_mse_mean=statistics.mean(row["dev_mse"] for row in group),
                               dev_mse_std=statistics.stdev(row["dev_mse"] for row in group) if len(group) > 1 else 0.,
                               run_ids=[row["run_id"] for row in group]))
    rankings.sort(key=lambda row: row["dev_mse_mean"])
    summary = dict(status=status["status"], selection_metric="unweighted dev MSE",
                   planned_runs=len(plan["runs"]), completed_runs=len(rows), test_evaluated=False,
                   best_run=rows[0] if rows else None, configuration_ranking=rankings,
                   selected_configuration=rankings[0] if len(rows) == len(plan["runs"]) else None)
    _write(output / "summary.json", summary)
    return summary


def run_sweep(data_dir, output_dir, base_config, grid=None, *, resume=False, plan_only=False):
    """Run one subprocess at a time; preserve failed/incomplete attempt outputs."""
    data_dir, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output == data_dir or output.is_relative_to(data_dir) or data_dir.is_relative_to(output):
        raise ValueError("Keep sweep output separate from prepared data")
    output.mkdir(parents=True, exist_ok=True)
    with _sweep_lock(output):
        if not resume and any(path.name != "sweep.lock" for path in output.iterdir()):
            raise ValueError("Sweep directory already contains files; use --resume or a fresh directory")
        plan = build_plan(data_dir, base_config, grid)
        plan_path = output / "sweep_plan.json"
        if plan_path.exists() and _read(plan_path) != plan:
            raise ValueError("Sweep plan, source code or training/dev data changed; choose a fresh output directory")
        for name in ("configs", "logs", "runs"):
            (output / name).mkdir(exist_ok=True)
        if not plan_path.exists():
            _write(plan_path, plan)
        for run in plan["runs"]:
            path = output / "configs" / f"{run['run_id']}.json"
            if path.exists() and _read(path) != run["config"]:
                raise ValueError(f"Generated config changed: {path}")
            if not path.exists():
                _write(path, run["config"])
        status_path = output / "status.json"
        status = _read(status_path) if status_path.exists() else dict(runs={})
        status["plan_sha256"] = _json_digest(plan)
        for run in plan["runs"]:
            status["runs"].setdefault(run["run_id"], dict(status="pending", attempts=[]))
        status["status"] = "planned" if plan_only else "running"
        _write_reports(output, plan, status)
        if plan_only:
            print(f"Planned {len(plan['runs'])} sequential fits: {plan_path}", flush=True)
            return _read(output / "summary.json")
        try:
            for index, run in enumerate(plan["runs"], 1):
                record = status["runs"][run["run_id"]]
                record["status"] = "pending"
                completed = _find_completed(output, run, plan)
                if completed is not None:
                    directory, metrics = completed
                    record.update(status="completed", output_dir=str(directory), metrics=metrics)
                    _write_reports(output, plan, status)
                    print(f"[{index}/{len(plan['runs'])}] Reusing {run['run_id']} dev MSE={metrics['dev']['model']['mse']:.6f}", flush=True)
                    continue
                attempt = 1
                while True:
                    directory, log = _attempt_paths(output, run["run_id"], attempt)
                    if not directory.exists() and not log.exists():
                        break
                    if not any(previous["attempt"] == attempt for previous in record["attempts"]):
                        record["attempts"].append(dict(attempt=attempt, output_dir=str(directory), log=str(log),
                                                       status="incomplete"))
                    attempt += 1
                attempt_record = dict(attempt=attempt, output_dir=str(directory), log=str(log), status="running",
                                      started_utc=datetime.now(timezone.utc).isoformat())
                # A stale running status belongs to an interrupted earlier runner.
                for previous in record["attempts"]:
                    if previous["status"] == "running":
                        previous["status"] = "interrupted"
                record["attempts"].append(attempt_record)
                record.update(status="running", output_dir=str(directory))
                _write_reports(output, plan, status)
                command = [sys.executable, "-u", "-m", "experiments.stints_attention_regression.train",
                           "--config", str(output / "configs" / f"{run['run_id']}.json"),
                           "--data-dir", str(data_dir), "--output-dir", str(directory)]
                print(f"[{index}/{len(plan['runs'])}] Running {run['run_id']} attempt {attempt}; log: {log}", flush=True)
                try:
                    with log.open("x") as stream:
                        process = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=False)
                    attempt_record["returncode"] = process.returncode
                    if process.returncode:
                        raise RuntimeError(f"Training exited {process.returncode}; inspect {log}")
                    metrics = _completed_run(directory, run, plan)
                    if metrics is None:
                        raise RuntimeError(f"Training did not produce complete artifacts; inspect {log}")
                except BaseException as error:
                    attempt_record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                          error=str(error), finished_utc=datetime.now(timezone.utc).isoformat())
                    record["status"] = attempt_record["status"]
                    raise
                attempt_record.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
                record.update(status="completed", metrics=metrics)
                _write_reports(output, plan, status)
                print(f"Completed {run['run_id']}: dev MSE={metrics['dev']['model']['mse']:.6f}", flush=True)
        except BaseException as error:
            status["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            _write_reports(output, plan, status)
            raise
        status["status"] = "completed"
        return _write_reports(output, plan, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config.json")
    parser.add_argument("--short-stint-weights", type=float, nargs="+")
    parser.add_argument("--garbage-time-weights", type=float, nargs="+")
    parser.add_argument("--dropouts", type=float, nargs="+")
    parser.add_argument("--learning-rates", type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config = _read(args.config)
    for key in ("epochs", "patience"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    grid = {key: getattr(args, key) for key in
            ("short_stint_weights", "garbage_time_weights", "dropouts", "learning_rates", "seeds")
            if getattr(args, key) is not None}
    run_sweep(args.data_dir, args.output_dir, config, grid, resume=args.resume, plan_only=args.plan_only)


if __name__ == "__main__":
    main()
