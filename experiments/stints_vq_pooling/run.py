"""Matched mean/contextual pooling fits using the same frozen VQ32 player types."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_unfiltered_bce import train as base
from . import train


SEEDS = (42,43,44)
POOLINGS = ("mean","contextual")
DATA = base.ROOT/"data"
PARENTS = base.ROOT.parent/"stints_vector_quantized/outputs/vq32"
OUTPUT = Path(__file__).resolve().parent/"outputs/lineup_composition"


def entries(root,config):
    return [(Path(root)/mode/f"seed_{seed}",config | dict(seed=seed,pooling=mode))
            for mode in POOLINGS for seed in SEEDS]


def _validate_parent_lock(parents):
    marker = base.read_json(parents/"frozen_models.json")
    for path,expected in marker["files_sha256"].items():
        if base.digest(Path(path)) != expected:
            raise ValueError("Frozen VQ32 parent study changed")


def fit_group(root,directory,parents,config,mode):
    if mode not in POOLINGS:
        raise ValueError("Unknown pooling recipe")
    for output,values in entries(root,config):
        if values["pooling"] != mode:
            continue
        if (output/"metrics.json").exists():
            saved = base.read_json(output/"config.json")
            if (saved["training"] != values or saved["input_sha256"] != base.provenance(directory/f"seed_{values['seed']}")
                    or saved["parent_checkpoint_sha256"] != base.digest(parents/f"seed_{values['seed']}"/"best.pt")):
                raise ValueError("Completed pooling configuration or sources differ")
        else:
            print(f"Training {output.relative_to(root)}",flush=True)
            train.run(directory/f"seed_{values['seed']}",output,parents/f"seed_{values['seed']}",values)


def freeze(root,directory,parents,config):
    expected = entries(root,config)
    if {path.parent for path in root.glob("*/seed_*/metrics.json")} != {path for path,_ in expected}:
        raise ValueError("Complete all six pooling fits before test evaluation")
    _validate_parent_lock(parents)
    initial,representation,sources = {},{},{}
    files = {str(parents/"frozen_models.json"):base.digest(parents/"frozen_models.json")}
    for output,values in expected:
        saved,metrics = [base.read_json(output/name) for name in ("config.json","metrics.json")]
        seed = values["seed"]
        parent = parents/f"seed_{seed}"/"best.pt"
        if (saved["training"] != values or saved["input_sha256"] != base.provenance(directory/f"seed_{seed}")
                or saved["parent_checkpoint_sha256"] != base.digest(parent)
                or saved.get("profile_count") != 32 or saved.get("profile_width") != 32
                or saved.get("frozen_player_profiles") is not True or saved.get("uses_player_ids") is not False
                or saved.get("test_used_during_training") is not False or saved.get("checkpoint_metric") != "dev_bce"
                or not isinstance(metrics.get("best_epoch"),int) or not isinstance(metrics.get("test_evaluated"),bool)):
            raise ValueError("Pooling fit provenance differs")
        if (initial.setdefault(seed,saved["initial_weight_sha256"]) != saved["initial_weight_sha256"]
                or representation.setdefault(seed,saved["frozen_representation_sha256"]) != saved["frozen_representation_sha256"]
                or sources.setdefault(seed,saved["input_sha256"]) != saved["input_sha256"]):
            raise ValueError("Matched pooling initialization or fixed representations differ")
        for path in (output/"best.pt",output/"config.json",parent):
            files[str(path)] = base.digest(path)
    marker = root/"frozen_models.json"
    if marker.exists():
        if base.read_json(marker)["files_sha256"] != files:
            raise ValueError("Frozen pooling study changed")
    else:
        base.write_json(marker,dict(runs=6,files_sha256=files,all_models_frozen_before_test=True,
            selection="per-fit dev BCE; mean/contextual comparison on mean dev BCE"))


def run(output_dir=OUTPUT,data_dir=DATA,parent_model_root=PARENTS,config=None,*,parallel=True,evaluate_test=True):
    root,directory,parents = [Path(path).resolve() for path in (output_dir,data_dir,parent_model_root)]
    config = train.configuration(config)
    if any(root == path or root.is_relative_to(path) or path.is_relative_to(root) for path in (directory,parents)):
        raise ValueError("Keep pooling outputs separate from source data and parent study")
    _validate_parent_lock(parents)
    matrix = dict(config=config,seeds=list(SEEDS),poolings=list(POOLINGS),expected_runs=6,
        data_dir=str(directory),parent_model_root=str(parents),parent_lock_sha256=base.digest(parents/"frozen_models.json"),
        profile_count=32,profile_width=32,conditioning="five-player lineup composition only",
        test_requested=evaluate_test)
    root.mkdir(parents=True,exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        old = base.read_json(path)
        if {k:v for k,v in old.items() if k != "test_requested"} != {k:v for k,v in matrix.items() if k != "test_requested"}:
            raise ValueError("Pooling study configuration differs")
        matrix["test_requested"] = bool(evaluate_test or old.get("test_requested"))
    base.write_json(path,matrix)
    if parallel:
        workers = []
        try:
            for mode in POOLINGS:
                log = (root/f"{mode}_training.log").open("a")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.stints_vq_pooling.run",
                    "--worker",mode,"--output-dir",str(root)],cwd=base.ROOT.parents[1],stdout=log,stderr=subprocess.STDOUT)
                workers.append((process,log))
            previous = -1
            while any(process.poll() is None for process,_ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count != previous:
                    print(f"Completed pooling fits: {count}/6",flush=True)
                    previous = count
                if any(process.poll() not in (0,None) for process,_ in workers):
                    raise RuntimeError("Pooling worker failed; inspect its log")
                time.sleep(1)
            if any(process.returncode != 0 for process,_ in workers):
                raise RuntimeError("Pooling worker failed")
        finally:
            for process,log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for mode in POOLINGS:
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
    parser.add_argument("--worker",choices=list(POOLINGS))
    args = parser.parse_args()
    if args.worker:
        matrix = base.read_json(args.output_dir/"matrix.json")
        fit_group(args.output_dir.resolve(),Path(matrix["data_dir"]),Path(matrix["parent_model_root"]),matrix["config"],args.worker)
    else:
        result = run(args.output_dir,args.data_dir,args.parent_model_root,dict(epochs=args.epochs),
                     parallel=not args.sequential,evaluate_test=not args.no_test)
        print({key:value for key,value in result.items() if isinstance(value,(str,int))})


if __name__ == "__main__":
    main()
