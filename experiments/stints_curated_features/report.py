"""Validate and report frozen feature-count and additive-control comparisons."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_game_split_vq32.report import _history, _verify_predictions
from . import train


HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"outputs/feature_comparison"
FAMILIES=("linear_additive","nonlinear_additive","interaction_mlp")
LABELS=dict(linear_additive="Linear additive",nonlinear_additive="Nonlinear additive",interaction_mlp="Matchup MLP")
POLICY_LABELS=dict(random_game="Random whole games",chronological_game="Chronological whole games")


def require(condition,message):
    if not condition:raise ValueError(message)


def discover(root):
    root=Path(root).resolve()
    matrix=base.read_json(root/"matrix.json")
    lock=base.read_json(root/"frozen_models.json")
    require(lock.get("all_models_frozen_before_test") is True,"Missing global pre-test freeze")
    for key in ("files_sha256","code_sha256"):
        for name,expected in lock[key].items():
            require(base.digest(Path(name))==expected,f"Frozen source or artifact changed: {name}")
    selection=base.read_json(matrix["selection_manifest"])
    require(selection.get("feature_selection_uses_outcomes") is False and selection.get("dev_opened") is False
            and selection.get("test_opened") is False,"Feature selection must use training features only")
    rows=[]
    alignment={}
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            spec=train.feature_spec(matrix["selection_manifest"],count)
            for candidate in matrix["candidates"]:
                for seed in matrix["seeds"]:
                    directory=root/policy/f"features_{count}"/candidate/f"seed_{seed}"
                    record=base.read_json(directory/"config.json")
                    measured=base.read_json(directory/"metrics.json")
                    parent=Path(matrix["data_dir"])/policy/f"seed_{seed}"
                    require(record["selected_feature_names"]==spec["feature_names"] and
                            record["selection_manifest_sha256"]==matrix["selection_manifest_sha256"],"Selected feature lists differ")
                    require(record["input_sha256"]==base.provenance(parent),"Fit input data differs")
                    require(record.get("test_used_during_training") is False and record["checkpoint_metric"]=="dev_bce",
                            "Unexpected checkpoint selection")
                    if candidate in train.LINEAR:
                        require(measured.get("converged") is True and
                                measured["gradient_inf_norm"]<=matrix["config"]["lbfgs_gradient_tolerance"],"Linear baseline did not converge")
                    if candidate=="interaction_mlp" and count==507 and matrix["config"]==train.DEFAULTS:
                        require(record.get("full_507_control_reproduced") is True,"The full-input control did not reproduce the previous model")
                    history=_history(directory,measured)
                    if measured["test_evaluated"]:
                        key=(policy,seed)
                        reference=alignment.get(key,(None,None))
                        observed,target,score=_verify_predictions(directory,*reference)
                        if key not in alignment:
                            with np.load(parent/"test.npz",allow_pickle=False) as archive:
                                require(np.array_equal(observed,archive["row_indices"]) and np.array_equal(target,archive["target"]),
                                        "Test predictions do not match frozen parent membership")
                            alignment[key]=(observed,target)
                        require(abs(score["bce"]-measured["test"]["model"]["bce"])<1e-12 and
                                score["decisive_accuracy"]==measured["test"]["model"]["decisive_accuracy"],"Saved test metrics differ")
                    rows.append(dict(policy=policy,feature_count=count,candidate=candidate,model_family=train.family(candidate),
                        seed=seed,directory=directory,record=record,metrics=measured,history=history))
    require(len(rows)==matrix["expected_runs"],"Complete the declared candidate matrix")
    tested=sum(row["metrics"]["test_evaluated"] for row in rows)
    require(tested in (0,len(rows)),"Finish all frozen test evaluations before reporting")
    return matrix,selection,rows


def aggregate(rows,matrix):
    groups=[]
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            for candidate in matrix["candidates"]:
                fits=[row for row in rows if row["policy"]==policy and row["feature_count"]==count and row["candidate"]==candidate]
                group=dict(policy=policy,feature_count=count,candidate=candidate,model_family=train.family(candidate),
                    parameter_count=fits[0]["record"]["parameter_count"],best_epochs=[row["metrics"]["best_epoch"] for row in fits],
                    total_fit_seconds=sum(row["metrics"]["elapsed_seconds"] for row in fits))
                for split in ("train","dev","test"):
                    for metric in ("bce","decisive_accuracy"):
                        values=[row["metrics"][split]["model"][metric] for row in fits if split in row["metrics"]]
                        group[f"{split}_{metric}"]=float(np.mean(values)) if values else None
                        group[f"{split}_{metric}_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
                group["dev_train_gap"]=group["dev_bce"]-group["train_bce"]
                groups.append(group)
    return groups


def validate_selection(document,groups,matrix):
    require(document.get("test_used_for_selection") is False,"Test must not select a feature count")
    tolerance=document["parsimony_tolerance"]
    require(tolerance==.0001,"The predeclared count tolerance changed")
    for policy in matrix["policies"]:
        candidates=[group for group in groups if group["policy"]==policy]
        order=lambda group:(group["dev_bce"],group["feature_count"],group["candidate"])
        strict=min(candidates,key=order)
        eligible=[group for group in candidates if group["dev_bce"]<=strict["dev_bce"]+tolerance]
        count=min(group["feature_count"] for group in eligible)
        recommended=min((group for group in eligible if group["feature_count"]==count),key=order)
        declared=document["policies"][policy]
        for key,expected in (("strict_best",strict),("recommended",recommended)):
            require(declared[key]["feature_count"]==expected["feature_count"] and
                    declared[key]["candidate"]==expected["candidate"],"Feature-count choice differs from frozen dev-only rule")
        for count in matrix["counts"]:
            expected=min((group for group in candidates if group["feature_count"]==count and group["candidate"] in train.LINEAR),key=order)
            require(declared["linear_penalty_by_count"][str(count)]["candidate"]==expected["candidate"],"Linear penalty differs from dev selection")


def fmt(value,accuracy=False):
    return "—" if value is None else f"{100*value:.2f}%" if accuracy else f"{value:.6f}"


def selected_groups(groups,document,matrix):
    index={(group["policy"],group["feature_count"],group["candidate"]):group for group in groups}
    result=[]
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            linear=document["policies"][policy]["linear_penalty_by_count"][str(count)]["candidate"]
            for candidate in (linear,"nonlinear_additive","interaction_mlp"):
                result.append(index[(policy,count,candidate)])
    return result


def plots(root,selected,matrix):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/stints_curated_features_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    colors=dict(linear_additive="#2563eb",nonlinear_additive="#059669",interaction_mlp="#d97706")
    fig,axes=plt.subplots(1,len(matrix["policies"]),figsize=(13,5),squeeze=False,sharey=True)
    for axis,policy in zip(axes[0],matrix["policies"]):
        for family in FAMILIES:
            rows=sorted((group for group in selected if group["policy"]==policy and group["model_family"]==family),key=lambda group:group["feature_count"])
            axis.plot([group["feature_count"] for group in rows],[group["dev_bce"] for group in rows],
                      marker="o",linewidth=2,color=colors[family],label=LABELS[family])
        axis.set(title=POLICY_LABELS[policy],xlabel="Player features",xticks=sorted(matrix["counts"]))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.6f}"))
        axis.grid(alpha=.2)
        axis.spines[["top","right"]].set_visible(False)
    axes[0,0].set_ylabel("Mean dev BCE · lower is better")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,.94))
    fig.suptitle("Curated features and additive controls",fontsize=18,weight="bold")
    fig.text(.5,.025,"Linear L2 is selected on dev separately at each count. Three fitted seeds; chronological partitions are shared.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.84))
    for suffix in ("png","svg"):fig.savefig(root/f"dev_feature_counts.{suffix}",dpi=180,facecolor="white")
    plt.close(fig)


def export_linear_coefficients(root,rows,document,matrix):
    import torch
    records=[]
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            candidate=document["policies"][policy]["linear_penalty_by_count"][str(count)]["candidate"]
            fits=[row for row in rows if row["policy"]==policy and row["feature_count"]==count and row["candidate"]==candidate]
            weights=np.stack([torch.load(row["directory"]/"best.pt",weights_only=True,map_location="cpu")["state_dict"]["scorer.weight"].numpy().ravel() for row in fits])
            names=fits[0]["record"]["selected_feature_names"]
            for index,name in enumerate(names):
                records.append(dict(policy=policy,feature_count=count,candidate=candidate,feature=name,
                    coefficient_mean=float(weights[:,index].mean()),coefficient_sd=float(weights[:,index].std(ddof=1)) if len(fits)>1 else None))
    pd.DataFrame(records).to_csv(root/"linear_coefficients.csv",index=False)


def run(run_root=OUTPUT):
    root=Path(run_root).resolve()
    matrix,features,rows=discover(root)
    groups=aggregate(rows,matrix)
    document=base.read_json(root/"dev_selection.json")
    validate_selection(document,groups,matrix)
    selected=selected_groups(groups,document,matrix)
    index={(group["policy"],group["feature_count"],group["candidate"]):group for group in groups}
    recommended={policy:index[(policy,choice["recommended"]["feature_count"],choice["recommended"]["candidate"])]
                 for policy,choice in document["policies"].items()}
    strict={policy:index[(policy,choice["strict_best"]["feature_count"],choice["strict_best"]["candidate"])]
            for policy,choice in document["policies"].items()}
    constants={}
    for policy in matrix["policies"]:
        reference=[row for row in rows if row["policy"]==policy and row["feature_count"]==matrix["counts"][0]
                   and row["candidate"]==matrix["candidates"][0]]
        constants[policy]={}
        for split in ("train","dev","test"):
            for metric in ("bce","decisive_accuracy"):
                values=[row["metrics"][split]["constant_baseline"][metric] for row in reference if split in row["metrics"]]
                constants[policy][f"{split}_{metric}"]=float(np.mean(values)) if values else None
    contrasts=[]
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            by_family={group["model_family"]:group for group in selected if group["policy"]==policy and group["feature_count"]==count}
            for left,right in (("linear_additive","nonlinear_additive"),("nonlinear_additive","interaction_mlp")):
                a,b=by_family[left],by_family[right]
                contrasts.append(dict(policy=policy,feature_count=count,reference=left,candidate=right,
                    dev_bce_change=b["dev_bce"]-a["dev_bce"],
                    test_bce_change=b["test_bce"]-a["test_bce"] if a["test_bce"] is not None else None,
                    test_accuracy_change_pp=100*(b["test_decisive_accuracy"]-a["test_decisive_accuracy"]) if a["test_decisive_accuracy"] is not None else None))
    summary=dict(run_count=len(rows),test_evaluated_runs=sum(row["metrics"]["test_evaluated"] for row in rows),
        groups=groups,selected_family_groups=selected,recommended=recommended,strict_best=strict,contrasts=contrasts,constant_reference=constants,
        primary_policy="chronological_game",recommendation_rule=document["recommendation_rule"],
        feature_selection_manifest=matrix["selection_manifest"],feature_domain_counts=features.get("domain_counts"),
        results=str(root/"RESULTS.md"))
    base.write_json(root/"summary.json",summary)
    pd.DataFrame(groups).to_csv(root/"all_candidates.csv",index=False)
    pd.DataFrame(selected).to_csv(root/"comparison.csv",index=False)
    pd.DataFrame(contrasts).to_csv(root/"interaction_contrasts.csv",index=False)
    plots(root,selected,matrix)
    export_linear_coefficients(root,rows,document,matrix)
    lines=["# Curated player features and additive baselines","",
        "The fixed source cohort contains **120,086 stints / 3,930 games** in 2023–24 through 2025–26. "
        "All player statistics are from the previous Regular Season. Whole-game random and chronological assignments, labels and per-column train-only preprocessing are unchanged.","",
        "Feature lists combine chronological training-profile quality checks with the predeclared exclusions from the earlier reliability audit. No dev or test outcomes rank individual features. "
        "Curated sets are nested and accompanied by reliability, raw-variance, semantic and correlation checks. "
        "The full 507-column input is a diagnostic control. Player style cues permit complementarity hypotheses; they are not direct measurements of pair synergy.","",
        "## Predeclared recommendation","",
        "Choose the smallest count within **0.0001 mean dev BCE** of the strict best candidate, then choose the lowest dev BCE at that count. "
        "Chronological evaluation is primary. Model family, linear penalty and count are selected before the global test barrier. "
        f"All {len(rows)} candidate checkpoints are frozen before any new test inference.","",
        "| Split | Recommended features | Model | Dev BCE | Test BCE | Decisive test accuracy |",
        "| --- | ---: | --- | ---: | ---: | ---: |"]
    for policy,group in recommended.items():
        lines.append(f"| {POLICY_LABELS[policy]} | {group['feature_count']} | {LABELS[group['model_family']]} | {fmt(group['dev_bce'])} | {fmt(group['test_bce'])} | {fmt(group['test_decisive_accuracy'],True)} |")
    lines += ["","Strict dev minima (before the parsimony allowance):",""]
    for policy,group in strict.items():
        lines.append(f"- {POLICY_LABELS[policy]}: {group['feature_count']} features, {LABELS[group['model_family']]}, dev BCE {group['dev_bce']:.6f}.")
    lines += ["","## Matched counts and models","",
        "Values are means across three fitted seeds. Accuracy excludes ties; BCE includes win=1, tie=0.5, loss=0. "
        "Chronological seeds share the same partition, and converged linear fits there are deterministic; seed spread is not an independent sampling confidence interval.","",
        "| Split | Features | Model | Linear L2 | Train BCE | Dev BCE | Test BCE | Decisive test accuracy |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in selected:
        penalty=f"{train.LINEAR[group['candidate']]:g}" if group["candidate"] in train.LINEAR else "—"
        lines.append(f"| {POLICY_LABELS[group['policy']]} | {group['feature_count']} | {LABELS[group['model_family']]} | {penalty} | {fmt(group['train_bce'])} | {fmt(group['dev_bce'])} | {fmt(group['test_bce'])} | {fmt(group['test_decisive_accuracy'],True)} |")
    lines += ["","Constant references predict the training partition's mean outcome credit:","",
        "| Split | Dev BCE | Test BCE | Decisive test accuracy |","| --- | ---: | ---: | ---: |"]
    for policy,reference in constants.items():
        lines.append(f"| {POLICY_LABELS[policy]} | {fmt(reference['dev_bce'])} | {fmt(reference['test_bce'])} | {fmt(reference['test_decisive_accuracy'],True)} |")
    lines += ["","## Additional nonlinear prediction","",
        "Deltas are candidate minus reference: negative BCE is better. Nonlinear additive scoring tests individual feature nonlinearity. "
        "The matchup MLP additionally permits nonlinear player-lineup and opponent effects. Architecture sizes and optimizers differ; "
        "a predictive gain does not identify causal synergy.","",
        "| Split | Features | Reference → candidate | Dev BCE change | Test BCE change | Accuracy change (pp) |",
        "| --- | ---: | --- | ---: | ---: | ---: |"]
    for item in contrasts:
        lines.append(f"| {POLICY_LABELS[item['policy']]} | {item['feature_count']} | {LABELS[item['reference']]} → {LABELS[item['candidate']]} | {item['dev_bce_change']:+.6f} | {fmt(item['test_bce_change'])} | {'—' if item['test_accuracy_change_pp'] is None else format(item['test_accuracy_change_pp'],'+.3f')} |")
    lines += ["","![Dev BCE by feature count and model](dev_feature_counts.png)","",
        "## Interpretation limits","",
        "Individual features do not guarantee strong signal, independent dimensions or useful lineup interactions. "
        "The selected measurements contain observed style and physical proxies, not uncollected wingspan, strength or vertical-jump tests. "
        "Missing prior-season profiles remain imputed. Neural models keep the earlier fixed optimizer/regularization settings; "
        "this comparison does not establish their best possible performance. Exported linear coefficients are associations on training-standardized inputs, "
        "not causal effects; random-seed normalizers differ. Random game splitting is retrospective; chronology tests forward transfer. "
        "The source cohort and model family have been explored before, so these results are not untouched external validation.","",
        "[Selected feature cards](../../selection/FEATURES.md) · [Frozen feature sets](../../selection/feature_sets.json) · "
        "[All candidates](all_candidates.csv) · [Model/count comparison](comparison.csv) · [Linear coefficients](linear_coefficients.csv) · "
        "[Machine-readable results](summary.json) · [Training representation diagnostics](representation_diagnostics.md)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=OUTPUT)
    result=run(parser.parse_args().run_root)
    print({key:value for key,value in result.items() if key in ("run_count","test_evaluated_runs","results")} )
