"""Matched mean versus lineup-conditioned pooling over 32 fixed player types."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from experiments.stints_unfiltered_bce.train import digest, read_json, write_json


POOLINGS = ("mean","contextual")
LABELS = dict(mean="Mean pooling, head fine-tuned",contextual="Lineup-conditioned pooling + head")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def _score(values,examples,label):
    require(isinstance(values,dict) and values.get("examples") == examples,f"{label}: cohort count differs")
    for name in ("bce","decisive_accuracy"):
        value = values.get(name)
        require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value),
                f"{label}: invalid {name}")
    require(values["bce"] >= 0 and 0 <= values["decisive_accuracy"] <= 1,f"{label}: invalid metrics")
    return values


def _representation_state(path):
    saved = torch.load(path,weights_only=True,map_location="cpu")
    return saved,{name:value for name,value in saved["state_dict"].items()
                  if name.startswith("encoder.") or name == "codebook.weight"}


def _aligned(before,after):
    with np.load(before,allow_pickle=False) as left,np.load(after,allow_pickle=False) as right:
        for key in ("row_indices","target"):
            require(key in left.files and key in right.files and np.array_equal(left[key],right[key]),
                    "Matched pooling test cohorts differ")


def discover(run_root):
    root = Path(run_root).resolve()
    matrix = read_json(root/"matrix.json")
    seeds = matrix["seeds"]
    require(isinstance(seeds,list) and bool(seeds) and len(seeds) == len(set(seeds)),"Require distinct fit seeds")
    require(set(matrix["poolings"]) == set(POOLINGS) and len(matrix["poolings"]) == 2
            and matrix["expected_runs"] == len(seeds)*2,"Declare both matched pooling recipes")
    expected = {(pooling,seed) for pooling in POOLINGS for seed in seeds}
    seen,rows,initial,inputs,representation = set(),[],{},{},{}
    parents = Path(matrix["parent_model_root"])
    parent_states,counts = {},{}
    for seed in seeds:
        parent = parents/f"seed_{seed}"
        parent_checkpoint,parent_states[seed] = _representation_state(parent/"best.pt")
        audit = read_json(parent/"combinations.json")
        require(audit["checkpoint_sha256"] == digest(parent/"best.pt")
                and audit["distinct_quantized_vectors"] == 32 and audit["occupied_prototypes_in_train"] == 32,
                "The frozen VQ32 source or representation audit differs")
        require(tuple(parent_states[seed]["codebook.weight"].shape) == (32,32),"Require 32 fixed 32D player types")
        counts[seed] = audit
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        directory = path.parent
        config,metrics = read_json(directory/"config.json"),read_json(path)
        training = config["training"]
        pooling,seed = training["pooling"],training["seed"]
        key = pooling,seed
        require(key in expected and key not in seen,"Unexpected or repeated pooling fit")
        seen.add(key)
        require(training == (matrix["config"] | dict(pooling=pooling,seed=seed))
                and config.get("model_config",{}).get("pooling") == pooling
                and config["model_config"].get("num_prototypes") == 32
                and config["model_config"].get("embedding_dim") == 32
                and config["model_config"].get("pool_hidden_dim") == matrix["config"]["pool_hidden_dim"]
                and config.get("uses_fixed_player_statistics") is True
                and config.get("uses_player_ids") is False
                and config.get("frozen_player_profiles") is True
                and config.get("profile_count") == 32 and config.get("profile_width",config.get("profile_feature_count")) == 32
                and config.get("checkpoint_metric") == "dev_bce" and config.get("test_used_during_training") is False,
                "Pooling configuration or frozen-profile provenance differs")
        parent = parents/f"seed_{seed}"
        require(config.get("parent_checkpoint_sha256") == digest(parent/"best.pt"),"Parent VQ32 checkpoint changed")
        current_inputs = config["input_sha256"]
        require(inputs.setdefault(seed,current_inputs) == current_inputs
                and all(counts[seed]["input_sha256"].get(name) == value for name,value in current_inputs.items()),
                "Pooling recipes use different prepared data")
        for field,index in (("initial_weight_sha256",initial),("frozen_representation_sha256",representation)):
            value = config.get(field)
            require(isinstance(value,str) and bool(value) and index.setdefault(seed,value) == value,
                    "Matched initialization or frozen representation differs")
        checkpoint,current = _representation_state(directory/"best.pt")
        require(set(current) == set(parent_states[seed])
                and all(torch.equal(value,parent_states[seed][name]) for name,value in current.items()),
                "Pooling training changed the frozen encoder or player types")
        require(checkpoint.get("epoch") == metrics.get("best_epoch"),"Selected checkpoint epoch differs")
        evaluated = metrics.get("test_evaluated")
        require(isinstance(evaluated,bool) and evaluated == ("test" in metrics),"Incomplete pooling test status")
        scores = {}
        for partition in ("train","dev","test"):
            if partition in metrics:
                scores[partition] = _score(metrics[partition]["model"],
                    counts[seed]["per_split"][partition]["examples"],f"{directory}/{partition}")
        require("train" in scores and "dev" in scores,"Missing pooling training/dev metrics")
        diagnostics = read_json(directory/"attention_diagnostics.json")
        require(diagnostics.get("pooling") == pooling
                and diagnostics.get("examples") == counts[seed]["per_split"]["dev"]["examples"]
                and diagnostics.get("lineups") == 2*diagnostics["examples"]
                and diagnostics.get("uniform_weight") == .2
                and len(diagnostics.get("per_type_weight_means",[])) == 32
                and len(diagnostics.get("per_type_weight_std",[])) == 32,
                "Dev attention diagnostic scope differs")
        for name in ("mean_entropy","mean_max_weight","mean_absolute_uniform_deviation"):
            value = diagnostics.get(name)
            require(isinstance(value,(int,float)) and math.isfinite(value),"Nonfinite pooling diagnostics")
        require(-1e-6 <= diagnostics["mean_entropy"] <= math.log(5)+1e-6
                and .2-1e-6 <= diagnostics["mean_max_weight"] <= 1+1e-6
                and diagnostics["mean_absolute_uniform_deviation"] >= 0,"Invalid pooling weight diagnostics")
        rows.append(dict(directory=directory,pooling=pooling,seed=seed,config=config,metrics=metrics,
                         scores=scores,diagnostics=diagnostics,combinations=counts[seed]))
    require(seen == expected,"Complete all six declared pooling fits")
    evaluated = sum(row["metrics"]["test_evaluated"] for row in rows)
    require(evaluated in (0,len(rows)),"Finish test evaluation for every frozen pooling fit")
    index = {(row["pooling"],row["seed"]):row for row in rows}
    if evaluated:
        for seed in seeds:
            _aligned(index[("mean",seed)]["directory"]/"test_predictions.npz",
                     index[("contextual",seed)]["directory"]/"test_predictions.npz")
    return matrix,rows


def _aggregate(rows):
    groups = []
    for pooling in POOLINGS:
        current = [row for row in rows if row["pooling"] == pooling]
        group = dict(pooling=pooling,seeds=[row["seed"] for row in current],
            best_epochs=[row["metrics"]["best_epoch"] for row in current])
        for partition in ("train","dev","test"):
            for metric in ("bce","decisive_accuracy"):
                values = [row["scores"][partition][metric] for row in current if partition in row["scores"]]
                group[f"{partition}_{metric}_mean"] = float(np.mean(values)) if values else None
                group[f"{partition}_{metric}_std"] = float(np.std(values,ddof=1)) if len(values)>1 else None
        group["dev_train_bce_gap"] = group["dev_bce_mean"]-group["train_bce_mean"]
        group["attention_diagnostics"] = {name:float(np.mean([row["diagnostics"][name] for row in current]))
            for name in ("mean_entropy","mean_max_weight","mean_absolute_uniform_deviation",
                         "fraction_lineups_nonuniform")}
        groups.append(group)
    return groups


def _fmt(value,percent=False):
    return "—" if value is None else f"{100*value:.2f}%" if percent else f"{value:.6f}"


def run(run_root):
    root = Path(run_root).resolve()
    matrix,rows = discover(root)
    groups = _aggregate(rows)
    by_name = {group["pooling"]:group for group in groups}
    winner = min(groups,key=lambda group:(group["dev_bce_mean"],group["pooling"]))
    deltas = {}
    for partition in ("dev","test"):
        for metric in ("bce","decisive_accuracy"):
            before,after = [by_name[name][f"{partition}_{metric}_mean"] for name in POOLINGS]
            deltas[f"{partition}_{metric}"] = after-before if before is not None and after is not None else None
    pre_pooling = [dict(seed=seed,unique_profiles=32,
        unique_stints=next(row for row in rows if row["seed"] == seed)["combinations"]["unique_stints"])
        for seed in matrix["seeds"]]
    summary = dict(run_count=len(rows),test_evaluated_runs=sum(row["metrics"]["test_evaluated"] for row in rows),
        selection_metric="mean dev BCE",winner=winner["pooling"],groups=groups,
        contextual_minus_mean=deltas,pre_pooling_counts=pre_pooling,
        profile_count=32,profile_width=32,frozen_player_profiles=True)
    write_json(root/"summary.json",summary)
    flattened = [{key:value for key,value in group.items() if key not in {"attention_diagnostics","seeds","best_epochs"}}
                 for group in groups]
    with (root/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    _markdown(root,matrix,rows,summary)
    return summary | dict(results=str(root/"RESULTS.md"))


def _markdown(root,matrix,rows,summary):
    config = matrix["config"]
    lines = ["# Lineup-conditioned pooling of 32 fixed player types","",
        "The 32 learned 32D player types and their 507→64→32 encoder are frozen from each selected VQ32 model. Both recipes fine-tune the same matchup head. The contextual recipe additionally learns one shared pooling rule conditioned on the five player types currently on court; no NBA team-ID input is introduced.","",
        "## Pooling formulas","",
        "For team T and player i, z(T,i) is the fixed 32D prototype vector. The lineup context is:","",
        "```text","q(T) = mean_i z(T,i)                         [32D]",
        "s(T,i) = vᵀ tanh(Wp z(T,i) + Wc q(T) + b)   [scalar]",
        "alpha(T,i) = exp(s(T,i)) / sum_j exp(s(T,j))",
        "u(T) = sum_i alpha(T,i) * z(T,i)             [32D]","```","",
        f"Wp and Wc each map 32 dimensions to {config['pool_hidden_dim']} hidden units. The same score network handles every player and both teams. Player ordering has no effect; repeated types get equal per-player weights and retain their multiplicity. The output vector v starts at zero, giving exactly 1/5 weights and the same initial predictions as mean pooling. The contextual score is nonlinear, so the lineup context can alter relative player weights rather than canceling in softmax.","",
        "The existing comparison input [u(H),u(A),u(H)−u(A),u(H)×u(A)] stays 128D. Pooling creates one 32D team summary; it does not change the frozen 32-type player codebook.","",
        "## Matched protocol","",
        f"The original 120,086 unfiltered stints and split/preprocessing seeds {matrix['seeds']} are reused. Each fit starts from its previously frozen VQ32 checkpoint. Within a seed, the mean and contextual variants instantiate identical parameters and share the full initialization; mean pooling ignores the extra pooling module. Both learn the matchup head, while only contextual pooling uses its attention weights.","",
        f"Train with equal-stint BCE, Adam learning rate {config['learning_rate']:g}, batch {config['batch_size']}, L2 {config['l2']:g}, at most {config['epochs']} epochs, patience {config['patience']}, min_delta {config['min_delta']:g}. Epoch zero is eligible. Checkpoints and recipe choice use dev BCE. All six checkpoints freeze before final test evaluation. The encoder/codebook remain byte-identical to their parents; no VQ auxiliary objective, codebook reinitialization, new player IDs, duration input, or starting-state input is used.","",
        "## Predictive results","",
        "Means ± sample standard deviations across the three saved seeds; seeds vary both random partitions and initialization. Accuracy covers decisive stints; ties remain as target 0.5 in BCE. Values are per-fit results, not ensemble scores or confidence intervals.","",
        "| Pooling | Train BCE | Dev BCE | Dev−train gap | Test BCE | Decisive test accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in summary["groups"]:
        bce,accuracy = _fmt(group["test_bce_mean"]),_fmt(group["test_decisive_accuracy_mean"],True)
        if group["test_bce_std"] is not None:
            bce += " ± "+_fmt(group["test_bce_std"])
        if group["test_decisive_accuracy_std"] is not None:
            accuracy += f" ± {100*group['test_decisive_accuracy_std']:.2f} pp"
        lines.append(f"| {LABELS[group['pooling']]} | {_fmt(group['train_bce_mean'])} | {_fmt(group['dev_bce_mean'])} | {_fmt(group['dev_train_bce_gap'])} | {bce} | {accuracy} |")
    lines += ["",f"Mean dev BCE selects **{summary['winner']}**. Contextual minus mean dev BCE: **{summary['contextual_minus_mean']['dev_bce']:+.6f}**. Test values do not select the recipe."]
    if summary["contextual_minus_mean"]["test_bce"] is not None:
        lines += ["",f"Contextual minus mean test BCE: **{summary['contextual_minus_mean']['test_bce']:+.6f}**; decisive accuracy: **{100*summary['contextual_minus_mean']['test_decisive_accuracy']:+.3f} percentage points**. These differences are descriptive and do not include training/model-selection uncertainty."]
    lines += ["","## Selected checkpoints","","| Pooling | Seed | Selected epoch | Completed epochs |",
              "| --- | ---: | ---: | ---: |"]
    for row in sorted(rows,key=lambda row:(row["pooling"],row["seed"])):
        lines.append(f"| {row['pooling']} | {row['seed']} | {row['metrics']['best_epoch']} | {row['metrics'].get('last_epoch','—')} |")
    lines += ["","## Unchanged representations before pooling","",
        "| Seed | Distinct player types | Distinct stint type combinations |","| --- | ---: | ---: |"]
    for counts in summary["pre_pooling_counts"]:
        lines.append(f"| {counts['seed']} | 32 | {counts['unique_stints']:,} |")
    lines += ["","These counts preserve five individual player types per side, ignore player order within teams, and retain home/away orientation. Contextual pooling changes how those unchanged type vectors are combined; it does not merge additional pre-pooling inputs.","",
        "## Attention diagnostics","",
        "Each run saves dev-only attention diagnostics beside its checkpoint. Uniform weights have entropy log(5) and maximum weight 0.2. These weights describe the model's representation, not causal player contributions. The following values average the per-fit dev diagnostics across seeds.","",
        "| Pooling | Mean entropy | Mean largest player weight | Mean absolute change from 0.2 | Nonuniform lineups |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for group in summary["groups"]:
        diagnostic = group["attention_diagnostics"]
        lines.append(f"| {group['pooling']} | {_fmt(diagnostic['mean_entropy'])} | {_fmt(diagnostic['mean_max_weight'])} | {_fmt(diagnostic['mean_absolute_uniform_deviation'])} | {_fmt(diagnostic['fraction_lineups_nonuniform'],True)} |")
    contextual = next(group for group in summary["groups"] if group["pooling"] == "contextual")
    if contextual["attention_diagnostics"]["mean_absolute_uniform_deviation"] < 1e-6:
        lines += ["", "The selected contextual models retained effectively uniform pooling weights. This training recipe did not learn meaningful lineup-specific reweighting; the tiny prediction differences do not establish an attention benefit or the absence of lineup interactions."]
    lines.append("")
    for row in sorted(rows,key=lambda row:(row["pooling"],row["seed"])):
        if row["diagnostics"] is not None:
            lines.append(f"- {row['pooling']}, seed {row['seed']}: [dev pooling weights]({row['pooling']}/seed_{row['seed']}/attention_diagnostics.json)")
    lines += ["","## Scope","",
        "The random stint partitions can share games. Player statistics are same-season final profiles, and the same holdout cohort has been used in earlier exploratory studies. Results are retrospective and do not establish future-game forecasting quality. Small metric differences are not evidence by themselves of meaningful lineup interactions.","",
        "[Grouped metrics](comparison.csv) · [Machine-readable results](summary.json)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({key:result[key] for key in ("run_count","test_evaluated_runs","results")})


if __name__ == "__main__":
    main()
