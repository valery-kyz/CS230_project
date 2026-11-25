"""Matched mean, type-composition and NBA-team-specific pooling results."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from experiments.stints_unfiltered_bce.train import digest,read_json,write_json
from experiments.stints_vq_pooling.train import state_hash
from .data import validate_team_vocabulary


MODES = ("mean","composition","team_composition")
LABELS = dict(mean="Mean pooling + head",composition="Type-composition pooling + head",
              team_composition="NBA-team + type-composition pooling + head")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def _score(values,count,label):
    require(isinstance(values,dict) and values.get("examples")==count,f"{label}: cohort count differs")
    for name in ("bce","decisive_accuracy"):
        value = values.get(name)
        require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value),
                f"{label}: invalid {name}")
    require(values["bce"]>=0 and 0<=values["decisive_accuracy"]<=1,f"{label}: invalid metrics")
    return values


def _aligned(left,right):
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        for name in ("row_indices","target"):
            require(name in a.files and name in b.files and np.array_equal(a[name],b[name]),
                    "Matched test rows or targets differ")


def _validate_diagnostics(values,mode,examples,num_teams):
    require(values.get("pooling")==mode and values.get("scope")=="dev only"
            and values.get("examples")==examples and values.get("lineups")==2*examples,
            "Pooling diagnostic scope differs")
    fields = ("mean_entropy","mean_max_weight","max_weight","mean_absolute_uniform_deviation",
              "fraction_nonuniform","type_interaction_norm","team_bias_norm")
    for name in fields:
        value = values.get(name)
        require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value),
                "Nonfinite or missing pooling diagnostics")
    require(-1e-6<=values["mean_entropy"]<=math.log(5)+1e-6
            and .2-1e-6<=values["mean_max_weight"]<=values["max_weight"]+1e-6
            and values["max_weight"]<=1+1e-6
            and values["mean_absolute_uniform_deviation"]>=0
            and 0<=values["fraction_nonuniform"]<=1
            and values["type_interaction_norm"]>=0 and values["team_bias_norm"]>=0,
            "Invalid pooling diagnostic values")
    means,slots = values.get("team_type_mean_weights"),values.get("team_type_player_slots")
    require(isinstance(means,list) and len(means)==num_teams
            and isinstance(slots,list) and len(slots)==num_teams
            and all(len(row)==32 for row in means) and all(len(row)==32 for row in slots),
            "Team/type diagnostic dimensions differ")
    require(sum(sum(row) for row in slots)==10*examples,"Diagnostic player appearances differ")
    for mean_row,count_row in zip(means,slots):
        for mean,count in zip(mean_row,count_row):
            require(isinstance(count,int) and not isinstance(count,bool) and count>=0
                    and ((count==0 and mean is None) or
                         (count>0 and isinstance(mean,(int,float)) and math.isfinite(mean) and 0<=mean<=1)),
                    "Invalid per-team/type mean weights")


def discover(run_root):
    root = Path(run_root).resolve()
    matrix = read_json(root/"matrix.json")
    seeds = matrix["seeds"]
    require(isinstance(seeds,list) and bool(seeds) and len(seeds)==len(set(seeds)),"Require distinct fit seeds")
    require(matrix.get("modes")==list(MODES) and matrix.get("expected_runs")==3*len(seeds),
            "Declare all three matched pooling recipes")
    expected = {(mode,seed) for mode in MODES for seed in seeds}
    parent_root = Path(matrix["parent_model_root"])
    parent_states,counts = {},{}
    for seed in seeds:
        parent = parent_root/f"seed_{seed}"
        saved = torch.load(parent/"best.pt",weights_only=True,map_location="cpu")
        parent_states[seed] = {name:value for name,value in saved["state_dict"].items()
                               if name.startswith("encoder.") or name=="codebook.weight"}
        require(tuple(parent_states[seed]["codebook.weight"].shape)==(32,32),"Require 32 fixed 32D types")
        counts[seed] = read_json(parent/"combinations.json")
        require(counts[seed]["checkpoint_sha256"]==digest(parent/"best.pt")
                and counts[seed]["distinct_quantized_vectors"]==32,"Parent representation audit differs")
    rows,seen,initial,representations,inputs,identities,vocabularies = [],set(),{},{},{},{},{}
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        directory = path.parent
        config,metrics = read_json(directory/"config.json"),read_json(path)
        training = config["training"]
        mode,seed = training["pooling"],training["seed"]
        require((mode,seed) in expected and (mode,seed) not in seen,"Unexpected or repeated fit")
        seen.add((mode,seed))
        vocabulary = validate_team_vocabulary(read_json(directory/"team_vocabulary.json"))
        num_teams = len(vocabulary)+1
        model = config["model_config"]
        require(training==(matrix["config"] | dict(pooling=mode,seed=seed))
                and model.get("pooling")==mode and model.get("num_teams")==num_teams
                and model.get("num_prototypes")==32 and model.get("embedding_dim")==32
                and config.get("profile_count")==32 and config.get("profile_width")==32
                and config.get("team_count")==len(vocabulary)
                and config.get("uses_fixed_player_statistics") is True
                and config.get("uses_player_ids") is False and config.get("frozen_player_profiles") is True
                and config.get("team_identity_input")== (mode=="team_composition")
                and config.get("sample_unit")=="stint" and config.get("checkpoint_metric")=="dev_bce"
                and config.get("test_used_during_training") is False,
                "Team pooling configuration or provenance differs")
        require(vocabularies.setdefault(seed,vocabulary)==vocabulary,"Matched team vocabularies differ")
        require(config.get("data_dir")==str(Path(matrix["data_dir"])/f"seed_{seed}"),"Prepared data directory differs")
        require(inputs.setdefault(seed,config["input_sha256"])==config["input_sha256"]
                and all(counts[seed]["input_sha256"].get(name)==value
                        for name,value in config["input_sha256"].items()),"Matched profile/stint sources differ")
        identity = config.get("team_identity_sha256")
        require(isinstance(identity,str) and bool(identity)
                and identities.setdefault(seed,identity)==identity,"Team identity sources differ")
        require(config.get("parent_checkpoint_sha256")==digest(parent_root/f"seed_{seed}"/"best.pt"),
                "Frozen parent checkpoint changed")
        for name,table in (("initial_weight_sha256",initial),("frozen_representation_sha256",representations)):
            value = config.get(name)
            require(isinstance(value,str) and bool(value) and table.setdefault(seed,value)==value,
                    "Matched initialization or frozen representation differs")
        saved = torch.load(directory/"best.pt",weights_only=True,map_location="cpu")
        selected = saved["state_dict"]
        current = {name:value for name,value in selected.items()
                   if name.startswith("encoder.") or name=="codebook.weight"}
        require(set(current)==set(parent_states[seed]) and all(
            torch.equal(value,parent_states[seed][name]) for name,value in current.items()),
            "Pooling training changed the frozen player encoder/codebook")
        require(state_hash(saved["state_dict"],representation_only=True)==config["frozen_representation_sha256"]
                and saved.get("team_vocabulary")==vocabulary
                and saved.get("team_identity_sha256")==identity
                and saved.get("epoch")==metrics.get("best_epoch"),"Checkpoint identity metadata differs")
        require(tuple(selected["type_interactions"].shape)==(32,32)
                and tuple(selected["team_type_bias.weight"].shape)==(num_teams,32),"Pooling parameter dimensions differ")
        for filename,key in (("type_interactions.npy","type_interactions"),("team_type_bias.npy","team_type_bias.weight")):
            if (directory/filename).exists():
                require(np.array_equal(np.load(directory/filename,allow_pickle=False),selected[key].numpy()),
                        "Exported pooling parameters differ from checkpoint")
        evaluated = metrics.get("test_evaluated")
        require(isinstance(evaluated,bool) and evaluated==("test" in metrics),"Incomplete test status")
        scores = {}
        for partition in ("train","dev","test"):
            if partition in metrics:
                scores[partition] = _score(metrics[partition]["model"],counts[seed]["per_split"][partition]["examples"],
                                           f"{directory}/{partition}")
        require("train" in scores and "dev" in scores,"Missing fitted scores")
        diagnostics = read_json(directory/"attention_diagnostics.json")
        _validate_diagnostics(diagnostics,mode,scores["dev"]["examples"],num_teams)
        require(abs(diagnostics["type_interaction_norm"]-float(selected["type_interactions"].norm()))<1e-5
                and abs(diagnostics["team_bias_norm"]-float(selected["team_type_bias.weight"][1:].norm()))<1e-5,
                "Diagnostics and selected parameter norms differ")
        rows.append(dict(directory=directory,mode=mode,seed=seed,config=config,metrics=metrics,scores=scores,
                         diagnostics=diagnostics,vocabulary=vocabulary,prototype_counts=counts[seed]))
    require(seen==expected,"Complete all nine declared pooling fits")
    evaluated = sum(row["metrics"]["test_evaluated"] for row in rows)
    require(evaluated in (0,len(rows)),"Finish every frozen test evaluation")
    if evaluated:
        index = {(row["mode"],row["seed"]):row for row in rows}
        for seed in seeds:
            for mode in MODES[1:]:
                _aligned(index[("mean",seed)]["directory"]/"test_predictions.npz",
                         index[(mode,seed)]["directory"]/"test_predictions.npz")
    if (root/"frozen_models.json").exists():
        for path,expected_hash in read_json(root/"frozen_models.json")["files_sha256"].items():
            require(digest(Path(path))==expected_hash,"Frozen study checkpoint/config/source changed")
    return matrix,rows


def _aggregate(rows):
    groups = []
    for mode in MODES:
        current = [row for row in rows if row["mode"]==mode]
        group = dict(pooling=mode,seeds=[row["seed"] for row in current],
            best_epochs=[row["metrics"]["best_epoch"] for row in current],
            known_team_counts=[len(row["vocabulary"]) for row in current])
        for partition in ("train","dev","test"):
            for metric in ("bce","decisive_accuracy"):
                values = [row["scores"][partition][metric] for row in current if partition in row["scores"]]
                group[f"{partition}_{metric}_mean"] = float(np.mean(values)) if values else None
                group[f"{partition}_{metric}_std"] = float(np.std(values,ddof=1)) if len(values)>1 else None
        group["dev_train_bce_gap"] = group["dev_bce_mean"]-group["train_bce_mean"]
        group["attention_diagnostics"] = {name:float(np.mean([row["diagnostics"][name] for row in current]))
            for name in ("mean_entropy","mean_max_weight","max_weight","mean_absolute_uniform_deviation",
                         "fraction_nonuniform","type_interaction_norm","team_bias_norm")}
        groups.append(group)
    return groups


def _fmt(value,percent=False):
    return "—" if value is None else f"{100*value:.2f}%" if percent else f"{value:.6f}"


def _delta(value):
    if value is None:
        return "—"
    return f"{value:+.3e}" if 0<abs(value)<1e-6 else f"{value:+.6f}"


def run(run_root):
    root = Path(run_root).resolve()
    matrix,rows = discover(root)
    groups = _aggregate(rows)
    index = {group["pooling"]:group for group in groups}
    winner = min(groups,key=lambda group:(group["dev_bce_mean"],group["pooling"]))["pooling"]
    comparisons = []
    for before,after in (("mean","composition"),("composition","team_composition"),("mean","team_composition")):
        delta = dict(baseline=before,candidate=after)
        for partition in ("dev","test"):
            for metric in ("bce","decisive_accuracy"):
                left,right = [index[name][f"{partition}_{metric}_mean"] for name in (before,after)]
                delta[f"{partition}_{metric}"] = right-left if left is not None and right is not None else None
        comparisons.append(delta)
    prototype_counts = [dict(seed=seed,unique_player_types=32,
        prototype_only_stint_combinations=next(row for row in rows if row["seed"]==seed)["prototype_counts"]["unique_stints"])
        for seed in matrix["seeds"]]
    summary = dict(run_count=len(rows),test_evaluated_runs=sum(row["metrics"]["test_evaluated"] for row in rows),
        selection_metric="mean dev BCE",winner=winner,groups=groups,comparisons=comparisons,
        profile_count=32,profile_width=32,frozen_player_profiles=True,
        prototype_only_counts=prototype_counts,team_counts={str(seed):len(next(
            row for row in rows if row["seed"]==seed)["vocabulary"]) for seed in matrix["seeds"]})
    write_json(root/"summary.json",summary)
    flat = [{key:value for key,value in group.items()
             if key not in {"seeds","best_epochs","known_team_counts","attention_diagnostics"}} for group in groups]
    with (root/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(flat[0]))
        writer.writeheader();writer.writerows(flat)
    _markdown(root,matrix,rows,summary)
    return summary | dict(results=str(root/"RESULTS.md"))


def _markdown(root,matrix,rows,summary):
    config = matrix["config"]
    lines = ["# NBA-team-specific type pooling over 32 fixed player profiles","",
        "This study keeps the 32 learned 32D player profiles and their 507→64→32 encoder frozen. It compares mean pooling, direct lineup-type composition interactions, and team-specific type preferences plus those interactions. The last variant has a distinct trainable preference vector for each NBA franchise; its home and away games use the same franchise row.","",
        "## Pooling formulas","",
        "For lineup T, let t(i) be player i's assigned type and n(T,k) the number of its five players assigned type k:","",
        "```text","c(T,k) = n(T,k) / 5",
        "s(T,i) = B[NBA_team(T), t(i)] + sum_k A[t(i),k] * c(T,k)",
        "alpha(T,i) = exp(s(T,i)) / sum_j exp(s(T,j))",
        "u(T) = sum_i alpha(T,i) * codebook[t(i)]       [32D]","```","",
        "A is a shared 32×32 type-interaction matrix. B has one 32D preference row per training NBA franchise, plus a masked unknown-team row. The composition control omits B; the mean control fixes all five weights at 1/5. Both learned tables start at zero, so all modes begin with identical uniform pooling, while A and B receive direct outcome gradients. There is no zero-output hidden attention gate. Repeated types retain multiplicity and receive equal per-player weights; player order is irrelevant.","",
        "The team vectors remain 32D, and the shared comparison head still consumes [u(H),u(A),u(H)−u(A),u(H)×u(A)] at 128D. The encoder/codebook are not updated or reseeded; no VQ auxiliary loss is optimized in this study.","",
        "## Matched protocol","",
        f"The original **120,086 unfiltered stints** and split/preprocessing seeds {matrix['seeds']} are reused. Three modes × {len(matrix['seeds'])} seeds give **{matrix['expected_runs']} fits**. Every mode starts from the same previously frozen VQ32 parent per seed, instantiates the same tables, and shares the full initial state. Both lookup tables and the head are optimized only where the selected pooling rule uses them.","",
        "NBA franchise IDs are read using only source-row/home-team/away-team identity columns. Vocabularies use training stints only; an unseen team has a zero team-specific effect. Each franchise shares its row across seasons and home/away sides; this is not a team-season model. Team identity adds information beyond the earlier lineup-only experiment.","",
        f"Adam learning rate {config['learning_rate']:g}, batch {config['batch_size']}, at most {config['epochs']} epochs, patience {config['patience']}, min_delta {config['min_delta']:g}. The data objective is equal-stint BCE with win=1, tie=0.5, loss=0. Scorer matrix L2={config['head_l2']:g}; pooling table L2={config['pool_l2']:g}. The pooling penalty is separated from the head penalty to avoid the prior attention module's regularization collapse. Checkpoints, including epoch zero, and recipe choice use dev BCE. All nine selected checkpoints freeze before final test evaluation.","",
        "## Prediction results","",
        "Means ± sample standard deviations across the three saved seeds; seeds change random stint partitions and initialization together. Accuracy covers decisive stints; tied targets remain in BCE. These are per-fit results, not ensemble scores or confidence intervals.","",
        "| Pooling | Train BCE | Dev BCE | Dev−train gap | Test BCE | Decisive test accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in summary["groups"]:
        bce,accuracy = _fmt(group["test_bce_mean"]),_fmt(group["test_decisive_accuracy_mean"],True)
        if group["test_bce_std"] is not None:
            bce += " ± "+_fmt(group["test_bce_std"])
        if group["test_decisive_accuracy_std"] is not None:
            accuracy += f" ± {100*group['test_decisive_accuracy_std']:.2f} pp"
        lines.append(f"| {LABELS[group['pooling']]} | {_fmt(group['train_bce_mean'])} | {_fmt(group['dev_bce_mean'])} | {_fmt(group['dev_train_bce_gap'])} | {bce} | {accuracy} |")
    lines += ["",f"Mean dev BCE numerically selects **{summary['winner']}**. Test performance does not select the pooling rule."]
    ordered = sorted(group["dev_bce_mean"] for group in summary["groups"])
    if len(ordered)>1 and ordered[1]-ordered[0]<1e-6:
        lines += ["",f"The two smallest mean dev losses differ by only **{ordered[1]-ordered[0]:.3e}**; this numerical ranking does not establish a practically meaningful advantage."]
    lines += ["",
        "| Candidate minus baseline | Dev ΔBCE | Test ΔBCE | Test Δaccuracy, pp |",
        "| --- | ---: | ---: | ---: |"]
    for comparison in summary["comparisons"]:
        accuracy = comparison["test_decisive_accuracy"]
        lines.append(f"| {comparison['candidate']} − {comparison['baseline']} | {_delta(comparison['dev_bce'])} | {_delta(comparison['test_bce'])} | {'—' if accuracy is None else f'{100*accuracy:+.3f}'} |")
    lines += ["","These differences are descriptive and exclude training/model-selection uncertainty. Extra team parameters or nonuniform weights do not by themselves establish a useful predictive gain.","",
        "## Do the pooling tables learn?","",
        "Values below average dev-only diagnostics from the selected checkpoints. Uniform pooling has entropy log(5), a largest player weight of 0.2, and zero A/B norms. A selected epoch-zero model can remain uniform even if later training learned nonzero tables.","",
        "| Pooling | Mean entropy | Mean largest weight | Maximum weight, mean across fits | Mean absolute deviation from 0.2 | Nonuniform lineups | A norm | B norm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in summary["groups"]:
        d = group["attention_diagnostics"]
        lines.append(f"| {group['pooling']} | {_fmt(d['mean_entropy'])} | {_fmt(d['mean_max_weight'])} | {_fmt(d['max_weight'])} | {_fmt(d['mean_absolute_uniform_deviation'])} | {_fmt(d['fraction_nonuniform'],True)} | {_fmt(d['type_interaction_norm'])} | {_fmt(d['team_bias_norm'])} |")
    lines += ["","| Pooling | Seed | Selected epoch | Completed epochs | Training NBA teams |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for row in sorted(rows,key=lambda row:(MODES.index(row["mode"]),row["seed"])):
        lines.append(f"| {row['mode']} | {row['seed']} | {row['metrics']['best_epoch']} | {row['metrics']['last_epoch']} | {len(row['vocabulary'])} |")
    learned = [row for row in rows if row["mode"]=="team_composition"]
    retained = sum(row["diagnostics"]["fraction_nonuniform"]>0 for row in learned)
    lines += ["",f"The team-specific variant retains nonuniform pooling in **{retained} of {len(learned)}** selected fits. Later parameter growth alone does not determine selection: the other runs may retain epoch zero if nonuniform weighting does not improve dev BCE. This study demonstrates that the direct tables can learn; its tiny aggregate prediction differences do not establish a useful generalization gain."]
    lines += ["","## Player representations and combination counts","",
        "The 32 player types remain exactly unchanged. The following are the parent audit's prototype-only combinations before pooling:","",
        "| Seed | Distinct player types | Prototype-only stint combinations |","| --- | ---: | ---: |"]
    for row in summary["prototype_only_counts"]:
        lines.append(f"| {row['seed']} | 32 | {row['prototype_only_stint_combinations']:,} |")
    lines += ["","These are **not full-input uniqueness counts** for the team-specific variant: identical prototype compositions can now produce different pooled vectors for different NBA franchises. Five types per side remain unordered multisets, with multiplicity and home/away orientation preserved.","",
        "## Learned tables and diagnostics","",
        "Each run saves `type_interactions.npy` (32×32), `team_type_bias.npy` (known teams plus unknown row, by 32 types), `team_vocabulary.json`, and dev-only `attention_diagnostics.json`. Team/type weight means describe model relevance conditional on the observed lineup, not causal player or franchise effects.",""]
    for row in sorted(rows,key=lambda row:(MODES.index(row["mode"]),row["seed"])):
        relative = f"{row['mode']}/seed_{row['seed']}"
        lines.append(f"- {row['mode']}, seed {row['seed']}: [pooling diagnostics]({relative}/attention_diagnostics.json) · [team preferences]({relative}/team_type_bias.npy)")
    lines += ["","## Scope","",
        "Statistics are same-season final profiles, and random stint partitions may share games. The same test cohort has already been used in earlier exploratory studies. Results are retrospective and do not establish future-game forecasting or independent validation of player ability. No duration cutoff, duration input, or starting-state input is added.","",
        "[Grouped metrics](comparison.csv) · [Machine-readable results](summary.json)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({name:result[name] for name in ("run_count","test_evaluated_runs","winner","results")})


if __name__ == "__main__":
    main()
