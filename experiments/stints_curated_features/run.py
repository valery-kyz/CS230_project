"""Compare curated feature counts and additive controls before test evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_game_split_vq32.verify import verify
from . import train


HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"stints_game_split_vq32/data"
SELECTION=HERE/"selection/feature_sets.json"
OUTPUT=HERE/"outputs/feature_comparison"
POLICIES=("random_game","chronological_game")
COUNTS=(120,180,507)
SEEDS=(42,43,44)


def verify_selection(path,directory):
    document=base.read_json(path)
    if (document.get("feature_selection_uses_outcomes") is not False
            or document.get("dev_opened") is not False or document.get("test_opened") is not False
            or document.get("reference_policy")!="chronological_game"):
        raise ValueError("Require outcome-free selection on chronological training profiles")
    seed=document["reference_seed"]
    state=base.read_json(Path(directory)/"chronological_game"/f"seed_{seed}"/"preprocessing.json")
    if document["reference_training_profile_indices"]!=state["training_profile_indices"]:
        raise ValueError("Feature selection used a different training-profile membership")
    sources=document.get("source_sha256",{})
    if not sources or any(base.digest(Path(name))!=expected for name,expected in sources.items()):
        raise ValueError("Feature-selection sources changed")
    return sources


def code_hashes():
    paths=[Path(__file__),HERE/"train.py",HERE/"model.py",Path(base.__file__),
           base.ROOT/"network.py",HERE.parent/"stints_game_split_vq32/verify.py"]
    selection_code=HERE/"selection.py"
    if selection_code.exists():paths.append(selection_code)
    return {str(path.resolve()):base.digest(path) for path in paths}


def jobs(root,counts=COUNTS,seeds=SEEDS):
    return [(policy,count,seed,Path(root)/policy/f"features_{count}")
            for policy in POLICIES for count in counts for seed in seeds]


def entries(root,counts=COUNTS,seeds=SEEDS):
    return [(policy,count,candidate,seed,directory/candidate/f"seed_{seed}")
            for policy,count,seed,directory in jobs(root,counts,seeds) for candidate in train.CANDIDATES]


def fit_job(root,directory,selection_manifest,policy,count,seed,config):
    if policy not in POLICIES:raise ValueError("Unknown split policy")
    data_dir=Path(directory)/policy/f"seed_{seed}"
    spec=train.feature_spec(selection_manifest,count)
    cache=train.load_data(data_dir,spec)
    design=None
    for candidate in train.CANDIDATES:
        output=Path(root)/policy/f"features_{count}"/candidate/f"seed_{seed}"
        if (output/"metrics.json").exists():
            train.check_completed(data_dir,output,spec,candidate,config,seed)
            continue
        if output.exists() and any(output.iterdir()):raise ValueError(f"Preserve incomplete fit and choose a fresh output root: {output}")
        print(f"Training {policy}/features_{count}/{candidate}/seed_{seed}",flush=True)
        if candidate in train.LINEAR:
            if design is None:
                design={name:train.mean_design(cache["profiles"],partition) for name,partition in cache["partitions"].items()}
            train.fit_linear(cache,output,candidate,config,seed,design)
        else:
            design=None
            train.fit_neural(cache,output,candidate,config,seed)
        train.check_completed(data_dir,output,spec,candidate,config,seed)


def dev_selection(root,counts=COUNTS,seeds=SEEDS):
    tolerance=.0001
    document=dict(metric="mean dev BCE across seeds",test_used_for_selection=False,
        recommendation_rule="Within 0.0001 of strict best mean dev BCE, prefer smallest feature count, then lowest dev BCE and stable candidate name",
        parsimony_tolerance=tolerance,policies={})
    for policy in POLICIES:
        ranking=[]
        for count in counts:
            for candidate in train.CANDIDATES:
                values=[base.read_json(Path(root)/policy/f"features_{count}"/candidate/f"seed_{seed}/metrics.json")["dev"]["model"]["bce"] for seed in seeds]
                ranking.append(dict(feature_count=count,candidate=candidate,model_family=train.family(candidate),
                                    dev_bce_mean=sum(values)/len(values)))
        order=lambda row:(row["dev_bce_mean"],row["feature_count"],row["candidate"])
        linear={str(count):min((row for row in ranking if row["feature_count"]==count and row["candidate"] in train.LINEAR),key=order)
                for count in counts}
        best={family:min((row for row in ranking if row["model_family"]==family),key=order)
              for family in ("linear_additive","nonlinear_additive","interaction_mlp")}
        def parsimonious(rows):
            best_value=min(row["dev_bce_mean"] for row in rows)
            eligible=[row for row in rows if row["dev_bce_mean"]<=best_value+tolerance]
            return min(eligible,key=lambda row:(row["feature_count"],row["dev_bce_mean"],row["candidate"]))
        document["policies"][policy]=dict(linear_penalty_by_count={key:row|dict(l2=train.LINEAR[row["candidate"]]) for key,row in linear.items()},
            best_by_family=best,global_best=min(ranking,key=order),strict_best=min(ranking,key=order),
            recommended=parsimonious(ranking),
            recommended_by_family={family:parsimonious([row for row in ranking if row["model_family"]==family]) for family in best},
            ranking=sorted(ranking,key=order))
    path=Path(root)/"dev_selection.json"
    if path.exists() and base.read_json(path)!=document:raise ValueError("Frozen dev selection changed")
    if not path.exists():base.write_json(path,document)
    return document


def freeze(root,directory,selection_manifest,config,counts=COUNTS,seeds=SEEDS):
    root,directory,selection_manifest=map(lambda p:Path(p).resolve(),(root,directory,selection_manifest))
    expected=entries(root,counts,seeds)
    actual={path.parent for path in root.glob("*/features_*/*/seed_*/metrics.json")}
    if actual!={path for *_,path in expected}:raise ValueError("Complete every model and feature-count candidate before test evaluation")
    matrix=base.read_json(root/"matrix.json")
    if (matrix["config"]!=config or matrix["counts"]!=list(counts) or matrix["seeds"]!=list(seeds)
            or matrix["code_sha256"]!=code_hashes() or matrix["selection_manifest_sha256"]!=base.digest(selection_manifest)):
        raise ValueError("Training sources, feature selection or experiment matrix changed")
    files=dict(matrix["data_sha256"])
    for name,expected_hash in files.items():
        if base.digest(Path(name))!=expected_hash:raise ValueError("Verified data changed")
    for policy,count,candidate,seed,output in expected:
        spec=train.feature_spec(selection_manifest,count)
        train.check_completed(directory/policy/f"seed_{seed}",output,spec,candidate,config,seed)
        for name in ("best.pt","config.json","history.csv"):
            files[str(output/name)]=base.digest(output/name)
    for path in (root/"matrix.json",root/"dev_selection.json",selection_manifest):
        files[str(path)]=base.digest(path)
    lock=dict(runs=len(expected),files_sha256=files,code_sha256=code_hashes(),
        all_models_frozen_before_test=True,selection="per-neural-fit dev BCE; linear ridge/count/family selected by mean dev BCE")
    path=root/"frozen_models.json"
    if path.exists():
        if {k:v for k,v in base.read_json(path).items() if k!="frozen_at_utc"}!=lock:
            raise ValueError("Frozen curated experiment changed")
    else:
        if any(base.read_json(output/"metrics.json")["test_evaluated"] for *_,output in expected):
            raise ValueError("Cannot create a pre-test freeze after test evaluation")
        base.write_json(path,lock|dict(frozen_at_utc=datetime.now(timezone.utc).isoformat()))
    return base.read_json(path)


def evaluate_all(root,directory,selection_manifest,config,counts=COUNTS,seeds=SEEDS):
    freeze(root,directory,selection_manifest,config,counts,seeds)
    for policy,count,candidate,seed,output in entries(root,counts,seeds):
        if not base.read_json(output/"metrics.json")["test_evaluated"]:
            train.evaluate_test(Path(directory)/policy/f"seed_{seed}",output,selection_manifest)
    freeze(root,directory,selection_manifest,config,counts,seeds)


def parallel_fit(root,workers):
    matrix=base.read_json(Path(root)/"matrix.json")
    pending=jobs(root,matrix["counts"],matrix["seeds"])
    running=[]
    try:
        while pending or running:
            while pending and len(running)<workers:
                policy,count,seed,_=pending.pop(0)
                log=(Path(root)/f"{policy}_features_{count}_seed_{seed}.log").open("a")
                process=subprocess.Popen([sys.executable,"-u","-m","experiments.stints_curated_features.run",
                    "--output-dir",str(root),"--worker",policy,str(count),str(seed)],
                    cwd=HERE.parents[1],stdout=log,stderr=subprocess.STDOUT)
                running.append((process,log,policy,count,seed))
            survivors=[]
            for process,log,policy,count,seed in running:
                status=process.poll()
                if status is None:survivors.append((process,log,policy,count,seed))
                else:
                    log.close()
                    if status:raise RuntimeError(f"Curated fit worker failed: {policy}/{count}/{seed}; inspect log")
                    print(f"Completed {policy}/features_{count}/seed_{seed}",flush=True)
            running=survivors
            if running:time.sleep(1)
    finally:
        for process,log,*_ in running:
            if process.poll() is None:
                process.terminate();process.wait()
            log.close()


def run(output_dir=OUTPUT,data_dir=DATA,selection_manifest=SELECTION,config=None,*,counts=COUNTS,seeds=SEEDS,workers=3,evaluate_test=True):
    root,directory,selection_manifest=map(lambda p:Path(p).resolve(),(output_dir,data_dir,selection_manifest))
    config=train.configuration(config)
    counts,seeds=tuple(counts),tuple(seeds)
    if (not counts or len(counts)!=len(set(counts)) or any(isinstance(v,bool) or not isinstance(v,int) or v<1 for v in counts)
            or not seeds or len(seeds)!=len(set(seeds)) or any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in seeds)
            or isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=3):
        raise ValueError("Require valid distinct counts/seeds and one to three workers")
    if root==directory or root.is_relative_to(directory) or directory.is_relative_to(root):raise ValueError("Keep outputs separate from data")
    audit=verify(directory)
    selection_sources=verify_selection(selection_manifest,directory)
    for count in counts:train.feature_spec(selection_manifest,count)
    matrix=dict(config=config,counts=list(counts),seeds=list(seeds),policies=list(POLICIES),candidates=list(train.CANDIDATES),
        expected_runs=len(POLICIES)*len(counts)*len(seeds)*len(train.CANDIDATES),data_dir=str(directory),
        selection_manifest=str(selection_manifest),selection_manifest_sha256=base.digest(selection_manifest),
        code_sha256=code_hashes(),data_sha256=audit["files_sha256"]|selection_sources,source_stints=audit["source_stints"],
        source_games=audit["source_games"],feature_timing="previous_season_regular_season",split_unit="whole_game")
    root.mkdir(parents=True,exist_ok=True)
    path=root/"matrix.json"
    if path.exists() and base.read_json(path)!=matrix:raise ValueError("Existing curated matrix differs")
    if not path.exists():base.write_json(path,matrix)
    if workers==1:
        for policy,count,seed,_ in jobs(root,counts,seeds):fit_job(root,directory,selection_manifest,policy,count,seed,config)
    else:parallel_fit(root,workers)
    dev_selection(root,counts,seeds)
    freeze(root,directory,selection_manifest,config,counts,seeds)
    if evaluate_test:evaluate_all(root,directory,selection_manifest,config,counts,seeds)
    if (HERE/"report.py").exists():
        from .report import run as report
        return report(root)
    return dict(output_dir=str(root),completed_fits=matrix["expected_runs"],test_evaluated=evaluate_test)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--selection-manifest",type=Path,default=SELECTION)
    parser.add_argument("--counts",type=int,nargs="+",default=list(COUNTS))
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--no-test",action="store_true")
    parser.add_argument("--worker",nargs=3,metavar=("POLICY","COUNT","SEED"))
    args=parser.parse_args()
    if args.worker:
        matrix=base.read_json(args.output_dir/"matrix.json")
        policy,count,seed=args.worker[0],int(args.worker[1]),int(args.worker[2])
        if policy not in matrix["policies"] or count not in matrix["counts"] or seed not in matrix["seeds"]:raise ValueError("Unknown worker job")
        fit_job(args.output_dir.resolve(),Path(matrix["data_dir"]),Path(matrix["selection_manifest"]),policy,count,seed,matrix["config"])
    else:
        result=run(args.output_dir,args.data_dir,args.selection_manifest,dict(epochs=args.epochs),
            counts=args.counts,seeds=args.seeds,workers=args.workers,evaluate_test=not args.no_test)
        print({key:value for key,value in result.items() if isinstance(value,(str,int,bool))})


if __name__=="__main__":main()
