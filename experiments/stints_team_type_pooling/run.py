"""Compare equal, composition-only, and NBA-team-conditioned pooling weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_unfiltered_bce import train as base
from . import data,train


SEEDS = (42,43,44)
DATA = base.ROOT/"data"
PARENTS = base.ROOT.parent/"stints_vector_quantized/outputs/vq32"
OUTPUT = train.EXPERIMENT/"outputs/team_type_composition"


def entries(root,config):
    return [(Path(root)/mode/f"seed_{seed}",config | dict(seed=seed,pooling=mode))
            for mode in train.MODES for seed in SEEDS]


def verify_parents(parents):
    lock = base.read_json(parents/"frozen_models.json")
    for name,expected in lock["files_sha256"].items():
        if base.digest(Path(name))!=expected:
            raise ValueError("Frozen VQ32 parent sources changed")


def fit_group(root,directory,parents,config,mode):
    if mode not in train.MODES:
        raise ValueError("Unknown team-pooling recipe")
    for output,values in entries(root,config):
        if values["pooling"]!=mode:
            continue
        seed = values["seed"]
        if (output/"metrics.json").exists():
            saved = base.read_json(output/"config.json")
            cache = data.load_cache(directory/f"seed_{seed}")
            if (saved["training"]!=values or saved["input_sha256"]!=cache["hashes"]
                    or saved["team_identity_sha256"]!=cache["team_identity_sha256"]
                    or base.read_json(output/"team_vocabulary.json")!=cache["team_vocabulary"]
                    or saved["parent_checkpoint_sha256"]!=base.digest(parents/f"seed_{seed}"/"best.pt")):
                raise ValueError("Completed team-pooling sources or settings changed")
        else:
            print(f"Training {output.relative_to(root)}",flush=True)
            train.run(directory/f"seed_{seed}",output,parents/f"seed_{seed}",values)


def freeze(root,directory,parents,config):
    expected = entries(root,config)
    if {path.parent for path in root.glob("*/seed_*/metrics.json")}!={path for path,_ in expected}:
        raise ValueError("Complete all nine team-pooling fits before test evaluation")
    verify_parents(parents)
    files = {str(parents/"frozen_models.json"):base.digest(parents/"frozen_models.json")}
    shared = {}
    for output,values in expected:
        record = base.read_json(output/"config.json")
        measured = base.read_json(output/"metrics.json")
        seed = values["seed"]
        if (record["training"]!=values or record["input_sha256"]!=base.provenance(directory/f"seed_{seed}")
                or record["parent_checkpoint_sha256"]!=base.digest(parents/f"seed_{seed}"/"best.pt")
                or record.get("profile_count")!=32 or record.get("profile_width")!=32
                or record.get("frozen_player_profiles") is not True or record.get("uses_player_ids") is not False
                or record.get("test_used_during_training") is not False or record.get("checkpoint_metric")!="dev_bce"
                or not isinstance(measured.get("best_epoch"),int) or not isinstance(measured.get("test_evaluated"),bool)):
            raise ValueError("Team-pooling provenance differs")
        signature = (record["input_sha256"],record["team_identity_sha256"],record["initial_weight_sha256"],
            record["frozen_representation_sha256"],base.read_json(output/"team_vocabulary.json"))
        if shared.setdefault(seed,signature)!=signature:
            raise ValueError("Matched team-pooling inputs, identities or initializations differ")
        for path in (output/"best.pt",output/"config.json",output/"team_vocabulary.json",parents/f"seed_{seed}"/"best.pt"):
            files[str(path)] = base.digest(path)
    path = root/"frozen_models.json"
    if path.exists():
        if base.read_json(path)["files_sha256"]!=files:
            raise ValueError("Frozen team-pooling study changed")
    else:
        base.write_json(path,dict(runs=9,files_sha256=files,selection="per-fit dev BCE",all_models_frozen_before_test=True))


def run(output_dir=OUTPUT,data_dir=DATA,parent_model_root=PARENTS,config=None,*,parallel=True,evaluate_test=True):
    root,directory,parents = [Path(path).resolve() for path in (output_dir,data_dir,parent_model_root)]
    config = train.configuration(config)
    if any(root==path or root.is_relative_to(path) or path.is_relative_to(root) for path in (directory,parents)):
        raise ValueError("Keep output separate from source data and parent checkpoints")
    verify_parents(parents)
    matrix = dict(config=config,seeds=list(SEEDS),modes=list(train.MODES),expected_runs=9,data_dir=str(directory),
        parent_model_root=str(parents),parent_lock_sha256=base.digest(parents/"frozen_models.json"),profile_count=32,
        profile_width=32,team_identity_scope="global NBA franchise, shared home/away and across seasons",test_requested=evaluate_test)
    root.mkdir(parents=True,exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        old = base.read_json(path)
        if {key:value for key,value in old.items() if key!="test_requested"}!={key:value for key,value in matrix.items() if key!="test_requested"}:
            raise ValueError("Team-pooling study settings differ")
        matrix["test_requested"] = bool(evaluate_test or old.get("test_requested"))
    base.write_json(path,matrix)
    if parallel:
        workers = []
        try:
            for mode in train.MODES:
                log = (root/f"{mode}_training.log").open("a")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.stints_team_type_pooling.run",
                    "--worker",mode,"--output-dir",str(root)],cwd=base.ROOT.parents[1],stdout=log,stderr=subprocess.STDOUT)
                workers.append((process,log))
            previous = -1
            while any(process.poll() is None for process,_ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count!=previous:
                    print(f"Completed team-pooling fits: {count}/9",flush=True)
                    previous = count
                if any(process.poll() not in (0,None) for process,_ in workers):
                    raise RuntimeError("Team-pooling worker failed; inspect its log")
                time.sleep(1)
            if any(process.returncode!=0 for process,_ in workers):
                raise RuntimeError("Team-pooling worker failed")
        finally:
            for process,log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for mode in train.MODES:
            fit_group(root,directory,parents,config,mode)
    freeze(root,directory,parents,config)
    if evaluate_test:
        for output,values in entries(root,config):
            if not base.read_json(output/"metrics.json")["test_evaluated"]:
                train.evaluate_test(directory/f"seed_{values['seed']}",output)
        freeze(root,directory,parents,config)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--parent-model-root",type=Path,default=PARENTS)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--sequential",action="store_true")
    parser.add_argument("--no-test",action="store_true")
    parser.add_argument("--worker",choices=list(train.MODES))
    args = parser.parse_args()
    if args.worker:
        matrix = base.read_json(args.output_dir/"matrix.json")
        fit_group(args.output_dir.resolve(),Path(matrix["data_dir"]),Path(matrix["parent_model_root"]),matrix["config"],args.worker)
    else:
        result = run(args.output_dir,args.data_dir,args.parent_model_root,dict(epochs=args.epochs),
                     parallel=not args.sequential,evaluate_test=not args.no_test)
        print({key:value for key,value in result.items() if isinstance(value,(str,int))})


if __name__=="__main__":
    main()
