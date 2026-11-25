"""Compare retrained and original models on identical >60s held-out stints."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import run as parent, report as old_report, train
from experiments.stints_curated_features.tie_aware import score
from . import prepare,run as runner

FAMILIES=old_report.FAMILIES
LABELS=old_report.LABELS
POLICY_LABELS=old_report.POLICY_LABELS
METRICS=("bce","decisive_accuracy","all_stint_accuracy","tie_fraction","always_home_accuracy")


def read_predictions(path):
    with np.load(path/"test_predictions.npz",allow_pickle=False) as data:
        return {name:data[name] for name in ("row_indices","target","logits")}


def evaluate(logits,target):
    result=score(logits,target,0.)
    return dict(bce=result["all_stint_bce"],decisive_accuracy=result["original_decisive_accuracy"],
        all_stint_accuracy=result["all_stint_accuracy"],tie_fraction=result["tie_fraction"],
        always_home_accuracy=result["always_home_accuracy"])


def align(old,new):
    if len(np.unique(old["row_indices"]))!=len(old["row_indices"]):raise ValueError("Duplicate original predictions")
    index=pd.Index(old["row_indices"]).get_indexer(new["row_indices"])
    if (index<0).any():raise ValueError("Filtered tests changed parent membership")
    if not np.array_equal(old["target"][index],new["target"]):raise ValueError("Labels changed")
    return {key:value[index] for key,value in old.items()}


def candidate_for(document,policy,family):
    return document["policies"][policy]["linear_penalty_by_count"]["120"]["candidate"] if family=="linear_additive" else family


def model_dir(root,policy,candidate,seed):
    return root/policy/"features_120"/candidate/f"seed_{seed}"


def game_bootstrap(before,after,audit):
    """Paired game resampling, averaging losses over fit seeds before resampling."""
    for old,new in zip(before,after):
        np.testing.assert_array_equal(new["row_indices"],after[0]["row_indices"])
        np.testing.assert_array_equal(old["row_indices"],new["row_indices"])
    y=after[0]["target"]
    losses=lambda values:np.logaddexp(0.,values["logits"])-y*values["logits"]
    delta=np.mean([losses(new)-losses(old) for old,new in zip(before,after)],axis=0)
    games=audit.iloc[after[0]["row_indices"]].game_id.to_numpy()
    _,groups=np.unique(games,return_inverse=True)
    sums=np.bincount(groups,weights=delta)
    counts=np.bincount(groups)
    rng=np.random.default_rng(20261117)
    indices=rng.integers(len(sums),size=(2000,len(sums)))
    estimates=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
    return dict(metric="new minus original BCE",games=len(sums),replicates=2000,
        mean=float(delta.mean()),lower95=float(np.quantile(estimates,.025)),upper95=float(np.quantile(estimates,.975)),
        method="Paired chronological test-game bootstrap; mean per-stint loss across 3 fit seeds; fixed DEV-selected candidates")


def plots(root,rows,comparison,new_selection):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/stints_gt60_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    for axis,policy in zip(axes,prepare.POLICIES):
        items=[row for row in comparison if row["policy"]==policy]
        x=np.arange(len(items))
        for shift,key,label,color in ((-.18,"old_bce","Original training","#94a3b8"),(.18,"new_bce",">60s training","#2563eb")):
            axis.scatter(x+shift,[row[key] for row in items],s=65,label=label,color=color,zorder=3)
        for index,row in enumerate(items):
            axis.plot([index-.18,index+.18],[row["old_bce"],row["new_bce"]],color="#cbd5e1",linewidth=1.5,zorder=1)
        axis.set(title=POLICY_LABELS[policy],xticks=x,xticklabels=[LABELS[row["family"]].replace(" ","\n",1) for row in items])
        axis.margins(x=.15,y=.15)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
        axis.grid(axis="y",alpha=.2)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Test BCE · same >60s test stints · lower is better")
    axes[1].legend(frameon=False,fontsize=9)
    fig.suptitle("Does excluding short stints help training?",fontsize=16,weight="bold")
    fig.tight_layout()
    for suffix in ("png","svg"):fig.savefig(root/f"matched_test_comparison.{suffix}",dpi=180,facecolor="white")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7.5),sharey=True)
    for i,policy in enumerate(prepare.POLICIES):
        for j,family in enumerate(FAMILIES):
            axis=axes[i,j]
            candidate=candidate_for(new_selection,policy,family)
            fits=[row for row in rows if row["policy"]==policy and row["candidate"]==candidate]
            for k,row in enumerate(fits):
                history=row["history"]
                for split,color in (("train","#2563eb"),("dev","#ea580c")):
                    axis.plot(history.epoch,history[f"{split}_bce"],color=color,alpha=.65,linewidth=1.2,label=split.capitalize() if k==0 else None)
                best=row["metrics"]["best_epoch"]
                axis.scatter([best],[row["metrics"]["dev"]["model"]["bce"]],color="#ea580c",s=16,zorder=3)
            axis.set_title(f"{POLICY_LABELS[policy]}\n{LABELS[family]}",fontsize=10)
            axis.set_xlabel("Optimization stage" if family=="linear_additive" else "Epoch")
            if family=="linear_additive":axis.set_xticks([0,1],["Constant","Converged"])
            axis.grid(alpha=.2)
            axis.spines[["top","right"]].set_visible(False)
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    axes[0,0].legend(frameon=False)
    axes[0,0].set_ylabel("BCE (without regularization penalty)")
    axes[1,0].set_ylabel("BCE (without regularization penalty)")
    fig.suptitle(">60s training histories · three seeds · dots show selected DEV checkpoints",fontsize=15,weight="bold")
    fig.tight_layout(rect=(0,0,1,.95))
    for suffix in ("png","svg"):fig.savefig(root/f"loss_curves.{suffix}",dpi=180,facecolor="white")
    plt.close(fig)


def run(root=runner.OUTPUT):
    root=Path(root).resolve()
    runner.freeze(root)
    matrix,_,rows=old_report.discover(root)
    groups=old_report.aggregate(rows,matrix)
    selected=base.read_json(root/"dev_selection.json")
    old_report.validate_selection(selected,groups,matrix)
    # Also validate original artifacts, predictions, and DEV-only choices.
    old_matrix,_,old_rows=old_report.discover(parent.OUTPUT)
    old_groups=old_report.aggregate(old_rows,old_matrix)
    old_selected=base.read_json(parent.OUTPUT/"dev_selection.json")
    old_report.validate_selection(old_selected,old_groups,old_matrix)
    if not all(row["metrics"]["test_evaluated"] for row in rows):raise ValueError("Finish frozen test inference")
    per_seed=[];durations=[];comparison=[];bootstrap={};selected_runs={}
    for policy in prepare.POLICIES:
        audit=pd.read_parquet(prepare.DATA/policy/"stints_audit.parquet")
        for family in FAMILIES:
            old_candidate=candidate_for(old_selected,policy,family)
            new_candidate=candidate_for(selected,policy,family)
            before=[];after=[]
            for seed in prepare.SEEDS:
                new=read_predictions(model_dir(root,policy,new_candidate,seed))
                old=align(read_predictions(model_dir(parent.OUTPUT,policy,old_candidate,seed)),new)
                seconds=audit.iloc[new["row_indices"]].duration_seconds.to_numpy()
                if not (seconds>60).all():raise ValueError("Unexpected short test stint")
                before.append(old);after.append(new)
                a,b=evaluate(old["logits"],old["target"]),evaluate(new["logits"],new["target"])
                per_seed.append(dict(policy=policy,family=family,seed=seed,old_candidate=old_candidate,new_candidate=new_candidate,
                    examples=len(seconds),**{f"old_{key}":a[key] for key in METRICS},**{f"new_{key}":b[key] for key in METRICS}))
                for label,mask in (("(60,120]",seconds<=120),("(120,240]",(seconds>120)&(seconds<=240)),("(240,infinity)",seconds>240)):
                    if not mask.any():continue
                    a,b=evaluate(old["logits"][mask],old["target"][mask]),evaluate(new["logits"][mask],new["target"][mask])
                    durations.append(dict(policy=policy,family=family,seed=seed,seconds=label,examples=int(mask.sum()),
                        old_bce=a["bce"],new_bce=b["bce"],old_decisive_accuracy=a["decisive_accuracy"],new_decisive_accuracy=b["decisive_accuracy"]))
            fits=[row for row in per_seed if row["policy"]==policy and row["family"]==family]
            item=dict(policy=policy,family=family,old_candidate=old_candidate,new_candidate=new_candidate)
            for key in METRICS:
                for stage in ("old","new"):
                    values=[row[f"{stage}_{key}"] for row in fits]
                    item[f"{stage}_{key}"]=float(np.mean(values))
                    item[f"{stage}_{key}_seed_sd"]=float(np.std(values,ddof=1))
            item["bce_change"]=item["new_bce"]-item["old_bce"]
            item["accuracy_change_pp"]=100*(item["new_decisive_accuracy"]-item["old_decisive_accuracy"])
            item["dev_bce"]=float(np.mean([row["metrics"]["dev"]["model"]["bce"] for row in rows if row["policy"]==policy and row["candidate"]==new_candidate]))
            item["best_epochs"]=[row["metrics"]["best_epoch"] for row in rows if row["policy"]==policy and row["candidate"]==new_candidate]
            comparison.append(item)
            if policy=="chronological_game":bootstrap[family]=game_bootstrap(before,after,audit)
        recommended=selected["policies"][policy]["recommended"]
        selected_runs[policy]=next(row for row in comparison if row["policy"]==policy and row["new_candidate"]==recommended["candidate"])
    # Exact candidate controls retain each original L2, including those not selected.
    controls=[]
    for policy,count,candidate,seed,directory in parent.entries(root,runner.COUNTS,prepare.SEEDS):
        new=read_predictions(directory)
        old=align(read_predictions(model_dir(parent.OUTPUT,policy,candidate,seed)),new)
        controls.append(dict(policy=policy,candidate=candidate,seed=seed,
            old_bce=evaluate(old["logits"],old["target"])["bce"],new_bce=evaluate(new["logits"],new["target"])["bce"]))
    pd.DataFrame(per_seed).to_csv(root/"matched_per_seed.csv",index=False)
    pd.DataFrame(comparison).to_csv(root/"matched_comparison.csv",index=False)
    pd.DataFrame(durations).to_csv(root/"duration_buckets.csv",index=False)
    pd.DataFrame(controls).to_csv(root/"fixed_candidate_controls.csv",index=False)
    pd.DataFrame(groups).to_csv(root/"all_candidates.csv",index=False)
    summary=dict(status="passed",fits=len(rows),tested_fits=len(rows),duration_policy="duration_seconds > 60",seasons=matrix["seasons"],
        source_stints=matrix["source_stints"],retained_stints=matrix["retained_stints"],comparison=comparison,
        dev_selected=selected_runs,chronological_paired_game_bootstrap=bootstrap,
        evaluation="Original and retrained predictions matched by original test row ID; no TEST choice of model, L2, epoch or threshold",
        accuracy="Decisive accuracy excludes ties; all-stint classification uses fixed threshold 0.5 and exact 0.5 predicts tie; BCE includes all ties")
    base.write_json(root/"summary.json",summary)
    plots(root,rows,comparison,selected)
    lines=["# Stints strictly longer than 60 seconds","",
        "Retained **70,798 of 120,086 stints** in **2023–24, 2024–25 and 2025–26**. Excluded 48,479 below 60 seconds and 809 exactly 60 seconds. "
        "The original whole-game train/dev/test memberships and order are preserved. Fixed 120 player features, previous-season statistics, batch 1024, "
        "unchanged architectures and BCE targets (home win=1, tie=0.5, home loss=0). Normalization is refitted using only unique profiles present in retained training stints.","",
        "All **42 fits** (two split policies, three seeds, five linear L2 values and two neural families) were frozen before test inference. "
        "Feature columns were predeclared using the original chronological training profiles. Checkpoints and linear L2 are selected by DEV BCE. "
        "Both original and retrained models below are scored on the **same >60s test rows**. Linear L2 is independently DEV-selected in each training experiment.","",
        "| Split | Model | Old test BCE | New test BCE | Change | Old decisive accuracy | New decisive accuracy | New all-stint accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in comparison:
        lines.append(f"| {POLICY_LABELS[row['policy']]} | {LABELS[row['family']]} | {row['old_bce']:.6f} | {row['new_bce']:.6f} | {row['bce_change']:+.6f} | {100*row['old_decisive_accuracy']:.2f}% | {100*row['new_decisive_accuracy']:.2f}% | {100*row['new_all_stint_accuracy']:.2f}% |")
    lines += ["","Negative BCE change is better. Means are over three fit seeds; chronological partitions are shared. "
        "Decisive accuracy excludes ties, while all-stint accuracy includes them. The fixed 0.5 decision rule generally predicts no ties; "
        "this remains a single outcome-credit score, not a three-class probability model. BCE always includes ties.","","## DEV-selected models",""]
    for policy,row in selected_runs.items():
        lines.append(f"- **{POLICY_LABELS[policy]}:** {LABELS[row['family']]}; DEV BCE {row['dev_bce']:.6f}; test BCE {row['new_bce']:.6f}; decisive accuracy {100*row['new_decisive_accuracy']:.2f}%; all-stint accuracy {100*row['new_all_stint_accuracy']:.2f}%. Selected epochs {row['best_epochs']}.")
    lines += ["","## Chronological paired uncertainty","",
        "Resample held-out games 2,000 times, pairing the old and new predictions and averaging per-stint losses over the three fit seeds before resampling. "
        "These intervals describe variation across the observed test games, conditional on these fits and DEV choices; they do not capture training-data uncertainty.","",
        "| Model | New − old BCE | 95% paired game interval |","| --- | ---: | ---: |"]
    for family,item in bootstrap.items():
        lines.append(f"| {LABELS[family]} | {item['mean']:+.6f} | [{item['lower95']:+.6f}, {item['upper95']:+.6f}] |")
    lines += ["","![Matched test comparison](matched_test_comparison.png)","","![Training and dev BCE](loss_curves.png)","",
        "## Limits","",
        "A duration cutoff removes examples and changes the population; it does not remove shot noise from retained stints. "
        "The matched test comparison separates that population change from the effect of retraining. The chronological test remains the primary forward evaluation. "
        "Random whole-game splitting measures retrospective performance. These cohorts have already supported repeated experiments, so this is not untouched external validation. "
        "Seed spread is not a confidence interval over independent test samples. This rerun holds three seasons and the selected 120 columns fixed; it does not expand to the earlier six-season dataset.","",
        "[All candidates](all_candidates.csv) · [Matched per-seed scores](matched_per_seed.csv) · [Duration buckets](duration_buckets.csv) · "
        "[Fixed candidate controls](fixed_candidate_controls.csv) · [Machine-readable results](summary.json)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=runner.OUTPUT)
    result=run(parser.parse_args().run_root)
    print(dict(status=result["status"],fits=result["fits"],dev_selected=result["dev_selected"]))
