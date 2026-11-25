"""Compare global and season-specific 4D team vectors across three fixed seeds."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR","/tmp/whole_game_small_team_mpl")
from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_small_team import data, train
from experiments.whole_game_small_team.run import completed as compact_completed


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = EXPERIMENT/"outputs/shuffled_team_season"
SEEDS = (42,43,44)
SPECIFICATIONS = (dict(experiment_name="global_team",team_scope="global"),
                  dict(experiment_name="team_season",team_scope="season"))
COMPONENTS = {"player_embeddings","player_encoder","outcome_head","home_logit"}


def configuration(values=None):
    values = dict(values or {})
    result = train.validate_config(values | dict(model_config=dict(kernel_l2=.001) | values.get("model_config",{})))
    source.require(result["team_disabled"] is False, "Keep learned team identities in both recipes")
    return result


def entries(root,config):
    return [(Path(root)/spec["experiment_name"]/f"seed_{seed}",
             train.validate_config(config | dict(experiment_name=spec["experiment_name"],seed=seed)),spec["team_scope"])
            for spec in SPECIFICATIONS for seed in SEEDS]


def completed(output,directory,values,scope,cache=None):
    metrics = compact_completed(output,directory,values,cache)
    saved = source.read(output/"config.json")
    vocabulary = source.read(output/"team_vocabulary.json")
    data.validate_team_vocabulary(vocabulary,scope)
    source.require(saved.get("team_scope") == scope and saved.get("team_vocabulary_size") == len(vocabulary)
        and isinstance(saved.get("initial_components"),dict) and set(saved["initial_components"]) == COMPONENTS,
        "Team identity scope or shared initialization metadata differs")
    if cache is not None:
        source.require(cache["team_scope"] == scope
            and saved.get("team_training_audit_sha256") == cache["team_training_audit_sha256"],
            "Training team identity source changed")
    return metrics


def fit_group(root,directory,config,group):
    spec = next((spec for spec in SPECIFICATIONS if spec["experiment_name"] == group),None)
    source.require(spec is not None,"Unknown team-season recipe")
    scope = spec["team_scope"]
    cache = data.load_cache(directory,team_scope=scope)
    for output,values,current in entries(root,config):
        if current != scope:
            continue
        if (output/"metrics.json").is_file():
            completed(output,directory,values,scope,cache)
        else:
            print(f"Training {output.relative_to(root)}",flush=True)
            train.run(directory,output,values,cache=cache,team_scope=scope)


def freeze(root,directory,config):
    expected = entries(root,config)
    source.require({path.parent for path in root.glob("*/seed_*/metrics.json")} == {path for path,_,_ in expected},
                   "Freeze all declared fits before test evaluation")
    initial,inputs,player_vocabulary,team_vocabularies = {},None,None,{}
    rows = []
    for output,values,scope in expected:
        metrics = completed(output,directory,values,scope)
        saved = source.read(output/"config.json")
        source.require(initial.setdefault(values["seed"],saved["initial_components"]) == saved["initial_components"],
                       "Shared player/encoder/head initializations differ")
        current_inputs = (saved["input_sha256"],saved["team_training_audit_sha256"])
        inputs = current_inputs if inputs is None else inputs
        current_players = source.read(output/"vocabulary.json")
        player_vocabulary = current_players if player_vocabulary is None else player_vocabulary
        source.require(inputs == current_inputs and player_vocabulary == current_players,
                       "Prepared data or global player identities differ")
        teams = source.read(output/"team_vocabulary.json")
        source.require(team_vocabularies.setdefault(scope,teams) == teams,"Team vocabulary changed within scope")
        rows.append((output,metrics,scope))
    hashes = {str(output/name):source.file_hash(output/name) for output,_,_ in rows
              for name in ("best.keras","config.json","vocabulary.json","team_vocabulary.json")}
    path = root/"frozen_models.json"
    if path.exists():
        source.require(source.read(path)["files_sha256"] == hashes,"Frozen models changed")
    else:
        train.base.write_json(path,dict(runs=len(rows),files_sha256=hashes,selection="dev outcome BCE",
            shared_initialization="player embeddings, player encoder, comparison head, home bias"))
    return rows


def run(output_dir=DEFAULT_OUTPUT,data_dir=data.DEFAULT_DATA,config=None,*,parallel=True,evaluate_test=True):
    root,directory = Path(output_dir).resolve(),Path(data_dir).resolve()
    config = configuration(config)
    split = source.read(directory/"split_manifest.json")
    source.require(split.get("protocol") == "random_game_permutation","Use shuffled whole-game data")
    matrix = dict(config=config,specifications=list(SPECIFICATIONS),seeds=list(SEEDS),expected_runs=6,
        data_dir=str(directory),split_seed=split["seed"],split_counts=split["split_game_counts"],
        split_sha256=source.file_hash(directory/"split_manifest.json"),test_requested=evaluate_test,
        all_models_frozen_before_test=True,comparison="independent season-specific versus global team vectors")
    root.mkdir(parents=True,exist_ok=True)
    path = root/"matrix.json"
    if path.exists():
        old = source.read(path)
        source.require({k:v for k,v in matrix.items() if k != "test_requested"} == {
            k:v for k,v in old.items() if k != "test_requested"},"Matrix configuration differs")
        matrix["test_requested"] = bool(evaluate_test or old.get("test_requested"))
    train.base.write_json(path,matrix)
    if parallel:
        workers = []
        try:
            for spec in SPECIFICATIONS:
                name = spec["experiment_name"]
                log = (root/f"{name}_training.log").open("a")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.whole_game_team_season.run",
                    "--worker",name,"--output-dir",str(root)],cwd=train.REPO,stdout=log,stderr=subprocess.STDOUT)
                workers.append((process,log))
            previous = -1
            while any(process.poll() is None for process,_ in workers):
                count = len(list(root.glob("*/seed_*/metrics.json")))
                if count != previous:
                    print(f"Completed fits: {count}/6",flush=True)
                    previous = count
                if any(process.poll() not in (0,None) for process,_ in workers):
                    raise RuntimeError("Team-season worker failed; inspect its log")
                time.sleep(1)
            source.require(all(process.returncode == 0 for process,_ in workers),"Team-season worker failed")
        finally:
            for process,log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for spec in SPECIFICATIONS:
            fit_group(root,directory,config,spec["experiment_name"])
    rows = freeze(root,directory,config)
    if evaluate_test:
        for scope in ("global","season"):
            pending = [output for output,metrics,current in rows if current == scope and not metrics["test_evaluated"]]
            if not pending:
                continue
            cache = data.load_cache(directory,training=False,team_scope=scope)
            for output in pending:
                print(f"Final test: {output.relative_to(root)}",flush=True)
                train.evaluate(output,cache=cache)
        freeze(root,directory,config)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir",type=Path,default=data.DEFAULT_DATA)
    parser.add_argument("--epochs",type=int,default=150)
    parser.add_argument("--worker",choices=[spec["experiment_name"] for spec in SPECIFICATIONS])
    parser.add_argument("--sequential",action="store_true")
    parser.add_argument("--no-test",action="store_true")
    args = parser.parse_args()
    if args.worker:
        matrix = source.read(args.output_dir/"matrix.json")
        fit_group(args.output_dir.resolve(),Path(matrix["data_dir"]),matrix["config"],args.worker)
    else:
        result = run(args.output_dir,args.data_dir,dict(epochs=args.epochs),
                     parallel=not args.sequential,evaluate_test=not args.no_test)
        print({key:result[key] for key in ("run_count","test_evaluated_runs","results")})


if __name__ == "__main__":
    main()
