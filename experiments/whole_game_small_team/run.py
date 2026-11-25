"""Matched compact whole-game fits, optionally sweeping kernel regularization."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR","/tmp/whole_game_small_team_mpl")
from experiments.whole_game_player_vectors import data as source
from . import train,data


SEEDS = (42,43,44)
SPECIFICATIONS = (dict(experiment_name="player_team",team_disabled=False),
                  dict(experiment_name="player_only",team_disabled=True))
DEFAULT_OUTPUT = train.EXPERIMENT/"outputs/shuffled_small_team"


def specifications(kernel_grid=None):
    if kernel_grid is None:
        return list(SPECIFICATIONS)
    values = tuple(kernel_grid)
    source.require(bool(values) and len(values) == len(set(values)) and all(isinstance(v,(int,float)) and not isinstance(v,bool)
        and 0 < v < float("inf") for v in values),"Require distinct positive finite kernel L2 strengths")
    return [spec | dict(experiment_name=f"{spec['experiment_name']}_l2_{str(value).replace('.','p')}",
                        model_config=dict(kernel_l2=value)) for value in values for spec in SPECIFICATIONS]


def entries(root,config,specs=SPECIFICATIONS):
    return [(Path(root)/spec["experiment_name"]/f"seed_{seed}",train.validate_config(config | spec | dict(seed=seed,
        model_config=config["model_config"] | spec.get("model_config",{})))) for spec in specs for seed in SEEDS]


def completed(output,directory,config,cache=None):
    for filename in ("config.json","metrics.json","best.keras","vocabulary.json","team_vocabulary.json"):
        source.require((output/filename).is_file() and (output/filename).stat().st_size > 0,
                       f"Incomplete fit: {output}/{filename}")
    saved,metrics = source.read(output/"config.json"),source.read(output/"metrics.json")
    source.require(all(saved.get(k) == v for k,v in config.items()) and saved.get("data_dir") == str(directory),
                   "Completed configuration differs")
    source.require(saved.get("loss") == "binary_crossentropy" and saved.get("auxiliary_losses") == []
        and saved.get("minute_share_input") is True and saved.get("test_used_during_training") is False
        and saved.get("checkpoint_metric") == "val_outcome_bce", "Compact model provenance differs")
    source.require(isinstance(metrics.get("best_epoch"),int) and isinstance(metrics.get("epochs_completed"),int)
        and 1 <= metrics["best_epoch"] <= metrics["epochs_completed"] <= config["epochs"]
        and isinstance(metrics.get("test_evaluated"),bool), "Invalid completion metadata")
    for name in ("train","dev"):
        source.require(metrics.get(name,{}).get("metrics",{}).get("examples",0) > 0, "Missing fitted metrics")
    if cache is not None:
        source.require(saved.get("input_sha256") == cache["hashes"]
            and source.read(output/"vocabulary.json") == cache["vocabulary"]
            and source.read(output/"team_vocabulary.json") == cache["team_vocabulary"], "Training inputs or identities changed")
    return metrics


def fit_group(root,directory,config,group,specs=SPECIFICATIONS):
    cache = data.load_cache(directory)
    for output,values in entries(root,config,specs):
        if values["experiment_name"] != group:
            continue
        if (output/"metrics.json").is_file():
            completed(output,directory,values,cache)
        else:
            print(f"Training {output.relative_to(root)}",flush=True)
            train.run(directory,output,values,cache=cache)


def freeze(root,directory,config,specs=SPECIFICATIONS):
    expected = entries(root,config,specs)
    source.require({p.parent for p in root.glob("*/seed_*/metrics.json")} == {p for p,_ in expected},
                   "Freeze all declared fits before test outcomes")
    initial,rows = {},[]
    for output,values in expected:
        metrics = completed(output,directory,values)
        saved = source.read(output/"config.json")
        source.require(isinstance(saved.get("initial_weight_sha256"),str)
            and initial.setdefault(values["seed"],saved["initial_weight_sha256"]) == saved["initial_weight_sha256"],
            "Team ablations must share initial weights")
        rows.append((output,metrics))
    hashes = {str(output/name):source.file_hash(output/name) for output,_ in rows
              for name in ("best.keras","config.json","vocabulary.json","team_vocabulary.json")}
    path = root/"frozen_models.json"
    if path.exists():
        source.require(source.read(path)["files_sha256"] == hashes,"Frozen models changed")
    else:
        train.base.write_json(path,dict(runs=len(rows),files_sha256=hashes,selection="dev outcome BCE"))
    return rows


def run(output_dir=DEFAULT_OUTPUT,data_dir=data.DEFAULT_DATA,config=None,*,parallel=True,evaluate_test=True,kernel_grid=None):
    root,directory = Path(output_dir).resolve(),Path(data_dir).resolve()
    config = train.validate_config(config)
    split = source.read(directory/"split_manifest.json")
    source.require(split.get("protocol") == "random_game_permutation","Use shuffled whole-game data")
    specs = specifications(kernel_grid)
    expected_count = len(specs)*len(SEEDS)
    matrix = dict(config=config,specifications=specs,seeds=list(SEEDS),expected_runs=expected_count,
        data_dir=str(directory),split_seed=split["seed"],split_counts=split["split_game_counts"],
        split_sha256=source.file_hash(directory/"split_manifest.json"),test_requested=evaluate_test,
        all_models_frozen_before_test=True)
    root.mkdir(parents=True,exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        old = source.read(path)
        source.require({k:v for k,v in matrix.items() if k != "test_requested"} == {
            k:v for k,v in old.items() if k != "test_requested"}, "Matrix configuration differs")
        matrix["test_requested"] = bool(old.get("test_requested") or evaluate_test)
    train.base.write_json(path,matrix)
    if parallel:
        workers = []
        try:
            for spec in specs:
                name = spec["experiment_name"]
                log = (root/f"{name}_training.log").open("a")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.whole_game_small_team.run",
                    "--worker",name,"--output-dir",str(root)],cwd=train.REPO,stdout=log,stderr=subprocess.STDOUT)
                workers.append((process,log))
            previous = -1
            while any(p.poll() is None for p,_ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count != previous:
                    print(f"Completed fits: {count}/{expected_count}",flush=True)
                    previous = count
                if any(p.poll() not in (0,None) for p,_ in workers):
                    raise RuntimeError("Small-model worker failed; inspect its log")
                time.sleep(1)
            source.require(all(p.returncode == 0 for p,_ in workers),"Small-model worker failed")
        finally:
            for process,log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for spec in specs:
            fit_group(root,directory,config,spec["experiment_name"],specs)
    rows = freeze(root,directory,config,specs)
    pending = [output for output,metrics in rows if not metrics["test_evaluated"]]
    if evaluate_test and pending:
        cache = data.load_cache(directory,training=False)
        for output in pending:
            print(f"Final test: {output.relative_to(root)}",flush=True)
            train.evaluate(output,cache=cache)
        freeze(root,directory,config,specs)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir",type=Path,default=data.DEFAULT_DATA)
    parser.add_argument("--worker")
    parser.add_argument("--epochs",type=int,default=150)
    parser.add_argument("--sequential",action="store_true")
    parser.add_argument("--no-test",action="store_true")
    parser.add_argument("--regularization-sweep",action="store_true")
    args = parser.parse_args()
    if args.worker:
        matrix = source.read(args.output_dir/"matrix.json")
        source.require(args.worker in {s["experiment_name"] for s in matrix["specifications"]},"Unknown worker family")
        fit_group(args.output_dir.resolve(),Path(matrix["data_dir"]),matrix["config"],args.worker,matrix["specifications"])
    else:
        output = args.output_dir
        if args.regularization_sweep and output == DEFAULT_OUTPUT:
            output = train.EXPERIMENT/"outputs/shuffled_small_team_regularization"
        result = run(output,args.data_dir,dict(epochs=args.epochs),parallel=not args.sequential,evaluate_test=not args.no_test,
                     kernel_grid=(1e-4,1e-3,1e-2) if args.regularization_sweep else None)
        print({k:v for k,v in result.items() if isinstance(v,(str,int))})


if __name__ == "__main__":
    main()
