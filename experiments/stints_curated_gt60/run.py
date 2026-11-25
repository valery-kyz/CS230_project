"""Rerun the frozen 120-feature comparison on stints strictly longer than 60s."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import run as parent, train
from . import prepare

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"outputs/comparison"
COUNTS=(120,)
SEEDS=prepare.SEEDS


def code_hashes():
    return parent.code_hashes() | {str(path.resolve()):base.digest(path) for path in (Path(__file__),Path(prepare.__file__))}


def freeze(root):
    root=Path(root).resolve()
    matrix=base.read_json(root/"matrix.json")
    if matrix["code_sha256"]!=code_hashes():raise ValueError("Training code changed")
    expected=parent.entries(root,matrix["counts"],matrix["seeds"])
    actual={path.parent for path in root.glob("*/features_*/*/seed_*/metrics.json")}
    if actual!={path for *_,path in expected}:raise ValueError("Finish the complete fit matrix before test")
    files=dict(matrix["data_sha256"])
    for path,sha in files.items():
        if base.digest(Path(path))!=sha:raise ValueError(f"Input changed: {path}")
    for policy,count,candidate,seed,directory in expected:
        train.check_completed(Path(matrix["data_dir"])/policy/f"seed_{seed}",directory,
            train.feature_spec(matrix["selection_manifest"],count),candidate,matrix["config"],seed)
        for name in ("best.pt","config.json","history.csv"):
            files[str(directory/name)]=base.digest(directory/name)
    for path in (root/"matrix.json",root/"dev_selection.json",Path(matrix["selection_manifest"])):
        files[str(path)]=base.digest(path)
    lock=dict(runs=len(expected),all_models_frozen_before_test=True,files_sha256=files,code_sha256=code_hashes())
    path=root/"frozen_models.json"
    if path.exists():
        if {k:v for k,v in base.read_json(path).items() if k!="frozen_at_utc"}!=lock:raise ValueError("Frozen models changed")
    else:
        if any(base.read_json(directory/"metrics.json")["test_evaluated"] for *_,directory in expected):
            raise ValueError("Cannot freeze after test evaluation")
        base.write_json(path,lock|dict(frozen_at_utc=datetime.now(timezone.utc).isoformat()))
    return lock


def parallel_fit(root,workers):
    pending=parent.jobs(root,COUNTS,SEEDS)
    running=[]
    try:
        while pending or running:
            while pending and len(running)<workers:
                policy,count,seed,_=pending.pop(0)
                log=(root/f"{policy}_seed_{seed}.log").open("a")
                process=subprocess.Popen([sys.executable,"-u","-m","experiments.stints_curated_gt60.run",
                    "--output-dir",str(root),"--worker",policy,str(seed)],cwd=HERE.parents[1],stdout=log,stderr=subprocess.STDOUT)
                running.append((process,log,policy,seed))
            survivors=[]
            for process,log,policy,seed in running:
                status=process.poll()
                if status is None:survivors.append((process,log,policy,seed))
                else:
                    log.close()
                    if status:raise RuntimeError(f"Fit failed: {policy}/{seed}; inspect log")
                    print(f"Completed {policy}/seed_{seed}",flush=True)
            running=survivors
            if running:time.sleep(1)
    finally:
        for process,log,*_ in running:
            if process.poll() is None:process.terminate();process.wait()
            log.close()


def run(output_dir=OUTPUT,workers=3):
    if not 1<=workers<=3:raise ValueError("Use one to three workers")
    root=Path(output_dir).resolve()
    audit=prepare.verify()
    # The feature set was fixed on the original chronological TRAIN partition.
    # Keep it unchanged to isolate filtering; refit scaling on retained TRAIN.
    sources=parent.verify_selection(parent.SELECTION,prepare.PARENT)
    config=train.configuration()
    matrix=dict(config=config,counts=list(COUNTS),seeds=list(SEEDS),policies=list(prepare.POLICIES),
        candidates=list(train.CANDIDATES),expected_runs=42,data_dir=str(prepare.DATA),
        selection_manifest=str(parent.SELECTION),selection_manifest_sha256=base.digest(parent.SELECTION),
        code_sha256=code_hashes(),data_sha256=audit["files_sha256"]|sources,
        source_stints=audit["source_stints"],retained_stints=audit["retained_stints"],seasons=audit["seasons"],
        duration_policy="duration_seconds > 60",split_unit="whole_game",feature_timing="previous_season_regular_season",
        feature_selection="Predeclared parent chronological-train-only 120 columns; unchanged for duration comparison")
    root.mkdir(parents=True,exist_ok=True)
    path=root/"matrix.json"
    if path.exists() and base.read_json(path)!=matrix:raise ValueError("Existing experiment differs")
    if not path.exists():base.write_json(path,matrix)
    if workers==1:
        for policy,count,seed,_ in parent.jobs(root,COUNTS,SEEDS):
            parent.fit_job(root,prepare.DATA,parent.SELECTION,policy,count,seed,config)
    else:parallel_fit(root,workers)
    parent.dev_selection(root,COUNTS,SEEDS)
    freeze(root)
    for policy,count,candidate,seed,directory in parent.entries(root,COUNTS,SEEDS):
        if not base.read_json(directory/"metrics.json")["test_evaluated"]:
            train.evaluate_test(prepare.DATA/policy/f"seed_{seed}",directory,parent.SELECTION)
    freeze(root)
    print(dict(completed_fits=42,test_evaluated=True,output_dir=str(root)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--worker",nargs=2,metavar=("POLICY","SEED"))
    args=parser.parse_args()
    if args.worker:
        matrix=base.read_json(args.output_dir/"matrix.json")
        policy,seed=args.worker[0],int(args.worker[1])
        if policy not in matrix["policies"] or seed not in matrix["seeds"]:raise ValueError("Unknown worker")
        parent.fit_job(args.output_dir,Path(matrix["data_dir"]),Path(matrix["selection_manifest"]),policy,120,seed,matrix["config"])
    else:run(args.output_dir,args.workers)


if __name__=="__main__":main()
