"""Freeze all matched outcome/soft-label fits before scoring >20s TEST stints."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import run as parent,train as curated
from . import prepare,targets,train

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"outputs/comparison"


def code_hashes():
    paths=(Path(__file__),Path(prepare.__file__),Path(targets.__file__),Path(train.__file__),HERE.parent/"stints_outcome_labels/targets.py")
    return parent.code_hashes()|{str(path.resolve()):base.digest(path) for path in paths}


def entries(root):
    return [(kind,*entry) for kind in targets.KINDS for entry in parent.entries(Path(root)/kind,(120,),prepare.SEEDS)]


def fit_job(root,policy,seed):
    matrix=base.read_json(root/"matrix.json")
    spec=curated.feature_spec(parent.SELECTION,120)
    directory=prepare.DATA/policy/f"seed_{seed}"
    for kind in targets.KINDS:
        cache=train.load_data(directory,spec,kind)
        design=None
        for candidate in curated.CANDIDATES:
            output=root/kind/policy/"features_120"/candidate/f"seed_{seed}"
            if (output/"metrics.json").exists():
                train.check_completed(directory,output,spec,candidate,matrix["config"],seed,kind)
                continue
            if output.exists() and any(output.iterdir()):raise ValueError(f"Preserve incomplete fit: {output}")
            print(f"Training {kind}/{policy}/{candidate}/seed_{seed}",flush=True)
            if candidate in curated.LINEAR:
                if design is None:design={name:curated.mean_design(cache["profiles"],part) for name,part in cache["partitions"].items()}
                train.fit_linear(cache,output,candidate,matrix["config"],seed,design)
            else:
                design=None
                train.fit_neural(cache,output,candidate,matrix["config"],seed)
            train.check_completed(directory,output,spec,candidate,matrix["config"],seed,kind)


def freeze(root):
    root=Path(root).resolve()
    matrix=base.read_json(root/"matrix.json")
    if matrix["code_sha256"]!=code_hashes():raise ValueError("Training code changed")
    expected=entries(root)
    actual={path.parent for path in root.glob("*/*/features_*/*/seed_*/metrics.json")}
    if actual!={path for *_,path in expected}:raise ValueError("Complete all 84 fits before test")
    files=dict(matrix["data_sha256"])
    for path,sha in files.items():
        if base.digest(Path(path))!=sha:raise ValueError(f"Input changed: {path}")
    initials={}
    for kind,policy,count,candidate,seed,directory in expected:
        train.check_completed(prepare.DATA/policy/f"seed_{seed}",directory,curated.feature_spec(parent.SELECTION,count),candidate,matrix["config"],seed,kind)
        record=base.read_json(directory/"config.json")
        key=(policy,candidate,seed)
        initial=record["initial_state_sha256"]
        if initials.setdefault(key,initial)!=initial:raise ValueError("The two target variants have different initial network states")
        for name in ("best.pt","config.json","history.csv"):
            files[str(directory/name)]=base.digest(directory/name)
    for path in (root/"matrix.json",root/"dev_selection.json",parent.SELECTION,*[root/kind/"dev_selection.json" for kind in targets.KINDS]):
        files[str(path)]=base.digest(path)
    lock=dict(runs=len(expected),all_models_frozen_before_test=True,files_sha256=files,code_sha256=code_hashes(),
        matched_initializations_verified=True,checkpoint_selection="Common outcome DEV BCE; label-specific linear L2 and family choices use common DEV BCE")
    path=root/"frozen_models.json"
    if path.exists():
        if {k:v for k,v in base.read_json(path).items() if k!="frozen_at_utc"}!=lock:raise ValueError("Frozen experiment changed")
    else:
        if any(base.read_json(directory/"metrics.json")["test_evaluated"] for *_,directory in expected):raise ValueError("Cannot freeze after test evaluation")
        base.write_json(path,lock|dict(frozen_at_utc=datetime.now(timezone.utc).isoformat()))
    return lock


def parallel_fit(root,workers):
    pending=[(policy,seed) for policy in prepare.POLICIES for seed in prepare.SEEDS]
    running=[]
    try:
        while pending or running:
            while pending and len(running)<workers:
                policy,seed=pending.pop(0)
                log=(root/f"{policy}_seed_{seed}.log").open("a")
                process=subprocess.Popen([sys.executable,"-u","-m","experiments.stints_soft_gt20.run","--output-dir",str(root),
                    "--worker",policy,str(seed)],cwd=HERE.parents[1],stdout=log,stderr=subprocess.STDOUT)
                running.append((process,log,policy,seed))
            survivors=[]
            for process,log,policy,seed in running:
                status=process.poll()
                if status is None:survivors.append((process,log,policy,seed))
                else:
                    log.close()
                    if status:raise RuntimeError(f"Fit failed: {policy}/{seed}; inspect worker log")
                    print(f"Completed both labels: {policy}/seed_{seed}",flush=True)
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
    labels=targets.prepare_labels()
    sources=parent.verify_selection(parent.SELECTION,prepare.PARENT)
    matrix=dict(config=curated.configuration(),counts=[120],seeds=list(prepare.SEEDS),policies=list(prepare.POLICIES),
        label_kinds=list(targets.KINDS),candidates=list(curated.CANDIDATES),expected_runs=84,data_dir=str(prepare.DATA),
        selection_manifest=str(parent.SELECTION),selection_manifest_sha256=base.digest(parent.SELECTION),code_sha256=code_hashes(),
        data_sha256=audit["files_sha256"]|labels["files_sha256"]|sources,
        source_stints=audit["source_stints"],retained_stints=audit["retained_stints"],seasons=audit["seasons"],
        duration_policy="duration_seconds > 20",formula=targets.FORMULA,context_features=[],
        selection_metric="Common DEV outcome BCE for both training targets; ties have half credit")
    root.mkdir(parents=True,exist_ok=True)
    path=root/"matrix.json"
    if path.exists() and base.read_json(path)!=matrix:raise ValueError("Existing matrix differs")
    if not path.exists():base.write_json(path,matrix)
    if workers==1:
        for policy in prepare.POLICIES:
            for seed in prepare.SEEDS:fit_job(root,policy,seed)
    else:parallel_fit(root,workers)
    selection={kind:parent.dev_selection(root/kind,(120,),prepare.SEEDS) for kind in targets.KINDS}
    path=root/"dev_selection.json"
    if path.exists() and base.read_json(path)!=selection:raise ValueError("DEV selection changed")
    if not path.exists():base.write_json(path,selection)
    freeze(root)
    for kind,policy,_,candidate,seed,directory in entries(root):
        if not base.read_json(directory/"metrics.json")["test_evaluated"]:
            curated.evaluate_test(prepare.DATA/policy/f"seed_{seed}",directory,parent.SELECTION)
            with np.load(directory/"test_predictions.npz",allow_pickle=False) as archive:
                values={key:archive[key] for key in archive.files}
            labels=targets.load(prepare.DATA/policy/f"seed_{seed}","test",dict(target=values["target"],row_indices=values["row_indices"]))
            result=base.read_json(directory/"metrics.json")
            result["test"]["soft_formula_bce"]=train.bce(values["logits"],labels["soft_target"])
            result["test"]["training_target_bce"]=train.bce(values["logits"],labels["soft_target"] if kind=="soft" else labels["outcome_target"])
            base.write_json(directory/"metrics.json",result)
    freeze(root)
    print(dict(completed_fits=84,test_evaluated=True,output_dir=str(root)),flush=True)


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
        fit_job(args.output_dir.resolve(),policy,seed)
    else:run(args.output_dir,args.workers)


if __name__=="__main__":main()
