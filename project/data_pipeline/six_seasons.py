"""Stage six-season collection and preparation, with local integrity gates.

Run from the repository root using the existing environment, for example:
    .venv/bin/python -m project.data_pipeline.six_seasons init

No stage trains a model. ``all`` runs the stages in order and stops on failure.
``prepare-stints`` retains every source stint by default, including intervals
shorter than 60 seconds, ties, and garbage time.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .verify_raw import verify_raw
from .verify_prepared import verify_prepared
from .features import CLEANING_POLICY

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
SOURCE = ROOT / "data/raw"
RAW = ROOT / "data/raw_6seasons"
AUDIT = ROOT / "data/integrity/six_seasons"
CONFIGS = [ROOT / "data/feature_plan.json", ROOT / "data/splits.json"]
STAGES = ("init", "profiles", "stints", "boxscores", "verify-raw",
          "prepare-stints", "prepare-whole-game", "verify-prepared")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(directory):
    """Hash source tables/reports, excluding endpoint caches and temporary files."""
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and not any("cache" in part.lower() for part in p.relative_to(directory).parts)
            and p.suffix in {".parquet", ".json", ".csv", ".npz"}}


def config_snapshot():
    return {str(path.relative_to(ROOT)): digest(path) for path in CONFIGS}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def read(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. Complete the preceding stage first.")
    return json.loads(path.read_text())


def check_originals():
    manifest = read(AUDIT / "manifest.json")
    if manifest["seasons"] != SEASONS or manifest["raw_dir"] != str(RAW):
        raise ValueError("The initialization manifest does not match this workflow.")
    if snapshot(SOURCE) != manifest["original_raw_sha256"]:
        raise ValueError("Original data/raw files changed since init; inspect before continuing.")
    return manifest


@contextmanager
def workflow_lock():
    # An OS lock is released after interruption, so retries need no stale-lock removal.
    AUDIT.mkdir(parents=True, exist_ok=True)
    with (AUDIT / "workflow.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another six-season stage is running; wait for it to finish.") from error
        yield


def initialize():
    manifest_path = AUDIT / "manifest.json"
    if manifest_path.exists():
        check_originals()
        if not RAW.is_dir():
            raise ValueError(f"Initialized raw directory is missing: {RAW}")
        print("Initialization already complete; preserving downloaded progress.")
        return
    if RAW.exists():
        raise ValueError(f"{RAW} already exists without this runner's manifest. "
                         "Move that directory aside before init; it will not be overwritten.")
    original = snapshot(SOURCE)
    if not original:
        raise ValueError(f"No original raw data found in {SOURCE}")
    shutil.copytree(SOURCE, RAW)
    if snapshot(RAW) != original or snapshot(SOURCE) != original:
        raise ValueError("Raw-data copy checksum mismatch. Do not continue.")
    # Preserve inherited provenance as a record of the copied three-season baseline.
    inherited = RAW / "provenance.json"
    if inherited.exists():
        inherited.rename(RAW / "baseline_provenance.json")
    write(manifest_path, dict(seasons=SEASONS, raw_dir=str(RAW),
          original_raw_sha256=original, created_utc=datetime.now(timezone.utc).isoformat()))
    print(f"PASS: copied and checksum-verified original data into {RAW}")


def run_module(stage, module, arguments):
    command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
    logs = AUDIT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log = logs / f"{stage}_{stamp}.log"
    print(f"Running: {shlex.join(command)}\nLog: {log}", flush=True)
    with log.open("w") as output:
        with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    output.write(line)
                    output.flush()
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    if code:
        raise ValueError(f"{stage} failed (exit {code}). See {log}; rerun this stage after resolving the error.")


def download(stage):
    check_originals()
    if stage == "profiles":
        run_module(stage, "project.download.profiles", ["--seasons", *SEASONS,
                   "--output-dir", RAW / "profiles", "--cache-dir", RAW / "cache/profiles"])
        report = read(RAW / "profiles/collection_report.json")
        if report.get("status") != "complete":
            raise ValueError("Profile collection is not complete. Inspect profiles/failures.json "
                             "and rerun the profiles stage; preparation remains blocked.")
        directory = RAW / "profiles"
    elif stage == "stints":
        run_module(stage, "project.download.stints", ["--seasons", *SEASONS,
                   "--include-playoffs", "--output-dir", RAW / "stints"])
        directory = RAW / "stints"
    else:
        check_download("stints")
        run_module(stage, "project.download.boxscores", ["--games-file", RAW / "stints/nba_games.parquet",
                   "--output-dir", RAW / "boxscores"])
        directory = RAW / "boxscores"
    write(AUDIT / f"{stage}.json", dict(files=snapshot(directory)))
    check_originals()
    print(f"PASS: {stage} completed. Continue with the next stage.")


def check_download(stage):
    recorded = read(AUDIT / f"{stage}.json")
    if recorded["files"] != snapshot(RAW / stage):
        raise ValueError(f"{stage} changed after its successful stage. Rerun {stage} before proceeding.")


def validate_raw():
    check_originals()
    for stage in ("profiles", "stints", "boxscores"):
        check_download(stage)
    before = snapshot(RAW)
    report = verify_raw(RAW, SEASONS, strict_collection=True)
    if snapshot(RAW) != before:
        raise ValueError("Raw files changed while validation was running.")
    write(AUDIT / "raw_verified.json", dict(report=report, files=before, configs=config_snapshot()))
    print(json.dumps(report, indent=2, default=str))
    print("PASS: raw integrity checks. Details: " + str(AUDIT / "raw_verified.json"))


def finalize_downloads():
    """Audit completed standalone downloads and the specific rotation exclusions."""
    check_originals()
    check_download("profiles")
    before = snapshot(RAW)
    report = verify_raw(RAW, SEASONS, strict_collection=True, audit_source_exclusions=True)
    if snapshot(RAW) != before:
        raise ValueError("Raw files changed while validation was running")
    path = RAW / "stints/source_game_exclusions.json"
    exclusions = report["source_quality"]["excluded_games"]
    write(path, exclusions)
    report["sha256"]["source_game_exclusions"] = digest(path)
    for stage in ("stints", "boxscores"):
        write(AUDIT / f"{stage}.json", dict(files=snapshot(RAW / stage)))
    check_originals()
    write(AUDIT / "raw_verified.json", dict(report=report, files=snapshot(RAW), configs=config_snapshot()))
    print(json.dumps(dict(status="passed", counts=report["counts"],
        excluded_games=len(exclusions), exclusion_scope="both current model datasets",
        incomplete_rotation_score_coverage=len(report["source_quality"]["games_with_incomplete_rotation_score_coverage"]),
        feature_count=report["feature_count"]), indent=2))
    print("PASS: completed downloads validated; source-quality exclusions recorded without deleting data.")
    print("Report: " + str(AUDIT / "raw_verified.json"))


def checked_raw_record():
    check_originals()
    record = read(AUDIT / "raw_verified.json")
    if record["files"] != snapshot(RAW) or record["configs"] != config_snapshot():
        raise ValueError("Raw data or preprocessing settings changed. Rerun verify-raw, "
                         "then prepare fresh datasets.")
    return record


def prepare(model, output_dir=None, stint_policy="all"):
    raw_record = checked_raw_record()
    suffix = "_unfiltered" if model == "stints" and stint_policy == "all" else ""
    output = Path(output_dir).resolve() if output_dir else ROOT / f"data/processed/{model}_6seasons{suffix}"
    if output.exists():
        print(f"Verifying existing prepared output before reuse: {output}", flush=True)
        try:
            existing = read(output / "summary.json")
            if model == "stints" and existing.get("stint_policy", "filtered") != stint_policy:
                raise ValueError("Existing dataset uses a different stint policy")
            if existing.get("cleaning_version", "legacy") != CLEANING_POLICY:
                raise ValueError("Existing dataset uses a different feature cleaning policy")
            report = verify_prepared(output, model, SEASONS, raw_dir=RAW)
        except (ValueError, OSError, KeyError) as error:
            raise ValueError(f"Existing prepared output failed verification: {error}. "
                             "Use a fresh --output-dir for this prepare stage.") from error
    else:
        policy_args = ["--stint-policy", stint_policy] if model == "stints" else []
        run_module(f"prepare-{model}", "project.data_pipeline.prepare",
                   ["--model", model, "--raw-dir", RAW, "--output-dir", output, *policy_args])
        report = verify_prepared(output, model, SEASONS, raw_dir=RAW)
    checked_raw_record()
    write(AUDIT / f"prepared_{model}.json", dict(data_dir=str(output), report=report,
          files=snapshot(output), raw_files=raw_record["files"], configs=raw_record["configs"]))
    print(json.dumps(report, indent=2, default=str))
    print(f"PASS: {model} prepared and verified at {output}")


def validate_prepared():
    raw_record = checked_raw_record()
    reports = {}
    for model in ("stints", "whole_game"):
        prepared = read(AUDIT / f"prepared_{model}.json")
        directory = Path(prepared["data_dir"])
        if (prepared["raw_files"] != raw_record["files"] or prepared["configs"] != config_snapshot()
                or prepared["files"] != snapshot(directory)):
            raise ValueError(f"{model} data changed or was prepared from older raw/configuration files.")
        reports[model] = verify_prepared(directory, model, SEASONS, raw_dir=RAW)
    checked_raw_record()
    write(AUDIT / "ready.json", dict(seasons=SEASONS, raw_dir=str(RAW), reports=reports,
          raw_files=raw_record["files"], configs=raw_record["configs"], test_evaluated=False))
    print(json.dumps(reports, indent=2, default=str))
    print("PASS: both six-season datasets are ready for training. No model was trained.")
    print("Final report: " + str(AUDIT / "ready.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "finalize-downloads", "all"))
    parser.add_argument("--output-dir", type=Path, help="Fresh destination for a prepare stage only")
    parser.add_argument("--stint-policy", choices=("all", "filtered"), default=None,
                        help="Keep every source stint by default; filtered opts into the previous exclusions")
    args = parser.parse_args()
    if args.output_dir and args.stage not in ("prepare-stints", "prepare-whole-game"):
        parser.error("--output-dir applies only to an individual prepare stage")
    if args.stint_policy is not None and args.stage not in ("prepare-stints", "all"):
        parser.error("--stint-policy applies only to prepare-stints or all")
    try:
        with workflow_lock():
            for stage in STAGES if args.stage == "all" else (args.stage,):
                if stage == "init":
                    initialize()
                elif stage in ("profiles", "stints", "boxscores"):
                    download(stage)
                elif stage == "verify-raw":
                    validate_raw()
                elif stage == "finalize-downloads":
                    finalize_downloads()
                elif stage.startswith("prepare-"):
                    prepare(stage.removeprefix("prepare-").replace("-", "_"), args.output_dir, args.stint_policy or "all")
                else:
                    validate_prepared()
    except (ValueError, OSError, KeyError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    except KeyboardInterrupt:
        print("\nStopped. Completed download caches are preserved; rerun the interrupted stage.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
