"""Audit and compare continuous targets against matched outcome-credit controls."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import train as curated,report as old_report
from experiments.stints_curated_features.tie_aware import score
from experiments.stints_curated_gt60.report import game_bootstrap,read_predictions
from experiments.stints_game_split_vq32.report import _history
from . import prepare,targets,train,run as runner

FAMILIES=old_report.FAMILIES
LABELS=old_report.LABELS
POLICY_LABELS=old_report.POLICY_LABELS


def evaluate(logits,outcome,soft):
    result=score(logits,outcome,0.)
    probability=np.exp(-np.logaddexp(0.,-np.asarray(logits,np.float64)))
    return dict(bce=result["all_stint_bce"],decisive_accuracy=result["original_decisive_accuracy"],
        all_stint_accuracy=result["all_stint_accuracy"],tie_fraction=result["tie_fraction"],
        always_home_accuracy=result["always_home_accuracy"],soft_bce=train.bce(logits,soft),
        credit_mse=result["credit_mse"],logit_std=float(np.std(logits)),
        mean_probability=float(np.mean(probability)),prediction_std=float(np.std(probability)))


def selected_candidate(selection,policy,family):
    return selection["policies"][policy]["linear_penalty_by_count"]["120"]["candidate"] if family=="linear_additive" else family


def discover(root,matrix):
    rows=[];alignment={}
    spec=curated.feature_spec(matrix["selection_manifest"],120)
    for kind,policy,_,candidate,seed,directory in runner.entries(root):
        source=prepare.DATA/policy/f"seed_{seed}"
        measured=train.check_completed(source,directory,spec,candidate,matrix["config"],seed,kind)
        record=base.read_json(directory/"config.json")
        if not measured["test_evaluated"]:raise ValueError("Complete frozen TEST inference")
        if candidate in curated.LINEAR and (not measured["converged"] or measured["gradient_inf_norm"]>matrix["config"]["lbfgs_gradient_tolerance"]):
            raise ValueError("Linear baseline did not converge")
        history=_history(directory,measured)
        pred=read_predictions(directory)
        part=base.load_partition(source,"test",len(np.load(source/"profiles.npy",mmap_mode="r",allow_pickle=False)))
        labels=targets.load(source,"test",part)
        np.testing.assert_array_equal(pred["target"],part["target"])
        np.testing.assert_array_equal(pred["row_indices"],part["row_indices"])
        key=(policy,seed)
        reference=alignment.setdefault(key,pred)
        for name in ("target","row_indices"):np.testing.assert_array_equal(pred[name],reference[name])
        metrics=evaluate(pred["logits"],pred["target"],labels["soft_target"])
        if abs(metrics["bce"]-measured["test"]["model"]["bce"])>1e-12:raise ValueError("Saved outcome BCE differs")
        if abs(metrics["soft_bce"]-measured["test"]["soft_formula_bce"])>1e-12:raise ValueError("Saved soft BCE differs")
        rows.append(dict(kind=kind,policy=policy,candidate=candidate,family=curated.family(candidate),seed=seed,
            directory=directory,metrics=measured,history=history,prediction=pred,labels=labels,test=metrics,record=record))
    return rows


def plots(root,rows,comparison,selection):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/stints_soft_gt20_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter,MaxNLocator
    colors=dict(outcome="#64748b",soft="#2563eb")
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for axis,policy in zip(axes,prepare.POLICIES):
        items=[row for row in comparison if row["policy"]==policy]
        for kind,shift,label in (("outcome",-.15,"0 / 0.5 / 1 targets"),("soft",.15,"Soft formula targets")):
            axis.scatter(np.arange(3)+shift,[row[f"{kind}_bce"] for row in items],label=label,color=colors[kind],s=65,zorder=3)
        for i,row in enumerate(items):axis.plot([i-.15,i+.15],[row["outcome_bce"],row["soft_bce"]],color="#cbd5e1",zorder=1)
        axis.set(title=POLICY_LABELS[policy],xticks=np.arange(3),xticklabels=[LABELS[f].replace(" ","\n",1) for f in FAMILIES])
        axis.margins(x=.15,y=.15);axis.grid(alpha=.2,axis="y");axis.spines[["top","right"]].set_visible(False)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
    axes[0].set_ylabel("Common TEST outcome BCE · lower is better")
    axes[1].legend(frameon=False)
    fig.suptitle("Soft targets vs outcome targets · same >20s test stints",fontsize=15,weight="bold")
    fig.tight_layout()
    for suffix in ("png","svg"):fig.savefig(root/f"target_comparison.{suffix}",dpi=180,facecolor="white")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharey=True)
    for i,policy in enumerate(prepare.POLICIES):
        for j,family in enumerate(FAMILIES):
            axis=axes[i,j]
            for kind in targets.KINDS:
                candidate=selected_candidate(selection[kind],policy,family)
                fits=[r for r in rows if r["kind"]==kind and r["policy"]==policy and r["candidate"]==candidate]
                for k,row in enumerate(fits):
                    axis.plot(row["history"].epoch,row["history"].dev_bce,color=colors[kind],alpha=.7,label=kind if k==0 else None)
                    axis.scatter([row["metrics"]["best_epoch"]],[row["metrics"]["dev"]["model"]["bce"]],color=colors[kind],s=16)
            axis.set_title(f"{POLICY_LABELS[policy]}\n{LABELS[family]}",fontsize=10)
            axis.set_xlabel("Optimization stage" if family=="linear_additive" else "Epoch")
            if family=="linear_additive":axis.set_xticks([0,1],["Constant","Converged"])
            else:axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.2);axis.spines[["top","right"]].set_visible(False)
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
    axes[0,0].legend(frameon=False)
    axes[0,0].set_ylabel("Common DEV outcome BCE")
    axes[1,0].set_ylabel("Common DEV outcome BCE")
    fig.suptitle("DEV histories · three seeds · dots show selected checkpoints",fontsize=15,weight="bold")
    fig.tight_layout(rect=(0,0,1,.94))
    for suffix in ("png","svg"):fig.savefig(root/f"dev_loss_curves.{suffix}",dpi=180,facecolor="white")
    plt.close(fig)


def run(root=runner.OUTPUT):
    root=Path(root).resolve()
    runner.freeze(root)
    matrix=base.read_json(root/"matrix.json")
    selection=base.read_json(root/"dev_selection.json")
    rows=discover(root,matrix)
    groups=[]
    for kind in targets.KINDS:
        for policy in prepare.POLICIES:
            for candidate in curated.CANDIDATES:
                fits=[row for row in rows if row["kind"]==kind and row["policy"]==policy and row["candidate"]==candidate]
                group=dict(kind=kind,policy=policy,candidate=candidate,family=curated.family(candidate))
                for split in ("train","dev"):
                    group[f"{split}_bce"]=float(np.mean([row["metrics"][split]["model"]["bce"] for row in fits]))
                for name in fits[0]["test"]:
                    values=[row["test"][name] for row in fits]
                    group[f"test_{name}"]=float(np.mean(values));group[f"test_{name}_seed_sd"]=float(np.std(values,ddof=1))
                group["best_epochs"]=[row["metrics"]["best_epoch"] for row in fits]
                groups.append(group)
    comparisons=[];paired={};duration_rows=[];calibration_rows=[]
    for policy in prepare.POLICIES:
        paired[policy]={}
        for family in FAMILIES:
            choices={kind:selected_candidate(selection[kind],policy,family) for kind in targets.KINDS}
            group={kind:next(row for row in groups if row["kind"]==kind and row["policy"]==policy and row["candidate"]==choices[kind]) for kind in targets.KINDS}
            item=dict(policy=policy,family=family,outcome_candidate=choices["outcome"],soft_candidate=choices["soft"])
            for kind in targets.KINDS:
                for metric in ("bce","decisive_accuracy","all_stint_accuracy","soft_bce","credit_mse","logit_std","prediction_std"):
                    item[f"{kind}_{metric}"]=group[kind][f"test_{metric}"]
            item["bce_change"]=item["soft_bce"]-item["outcome_bce"]
            item["accuracy_change_pp"]=100*(item["soft_decisive_accuracy"]-item["outcome_decisive_accuracy"])
            # The outer soft_bce field above means common outcome BCE under
            # soft training. soft_soft_bce is BCE against formula labels.
            comparisons.append(item)
            fit_sets={kind:sorted([row for row in rows if row["kind"]==kind and row["policy"]==policy and row["candidate"]==choices[kind]],key=lambda r:r["seed"]) for kind in targets.KINDS}
            if policy=="chronological_game":
                audit=pd.read_parquet(prepare.DATA/policy/"stints_audit.parquet")
                precise=lambda fits:[{**r["prediction"],"logits":r["prediction"]["logits"].astype(np.float64),"target":r["prediction"]["target"].astype(np.float64)} for r in fits]
                interval=game_bootstrap(precise(fit_sets["outcome"]),precise(fit_sets["soft"]),audit)
                interval["metric"]="soft-trained minus outcome-trained outcome BCE"
                paired[policy][family]=interval
            for kind,fits in fit_sets.items():
                for row in fits:
                    seconds=row["labels"]["seconds"]
                    for label,mask in (("(20,60]",seconds<=60),("(60,120]",(seconds>60)&(seconds<=120)),("(120,240]",(seconds>120)&(seconds<=240)),("(240,infinity)",seconds>240)):
                        if mask.any():
                            values=evaluate(row["prediction"]["logits"][mask],row["prediction"]["target"][mask],row["labels"]["soft_target"][mask])
                            duration_rows.append(dict(kind=kind,policy=policy,family=family,seed=row["seed"],seconds=label,examples=int(mask.sum()),**values))
                    p=np.exp(-np.logaddexp(0.,-row["prediction"]["logits"].astype(np.float64)))
                    assignments=np.minimum((p*10).astype(int),9)
                    for bucket in range(10):
                        mask=assignments==bucket
                        if mask.any():calibration_rows.append(dict(kind=kind,policy=policy,family=family,seed=row["seed"],bin_lower=bucket/10,bin_upper=(bucket+1)/10,
                            examples=int(mask.sum()),prediction_mean=float(p[mask].mean()),observed_outcome_credit=float(row["prediction"]["target"][mask].mean())))
    recommended={}
    for policy in prepare.POLICIES:
        recommended[policy]={}
        for kind in targets.KINDS:
            choice=selection[kind]["policies"][policy]["recommended"]
            selected=next(row for row in groups if row["kind"]==kind and row["policy"]==policy and row["candidate"]==choice["candidate"])
            expected=min((row for row in groups if row["kind"]==kind and row["policy"]==policy),key=lambda r:(r["dev_bce"],r["candidate"]))
            if selected["candidate"]!=expected["candidate"]:raise ValueError("DEV selection mismatch")
            recommended[policy][kind]=selected
        recommended[policy]["overall_dev_choice"]=min(targets.KINDS,key=lambda kind:(recommended[policy][kind]["dev_bce"],kind))
    constants={policy:{split:float(np.mean([row["metrics"][split]["constant_baseline"]["bce"] for row in rows if row["kind"]=="outcome" and row["policy"]==policy and row["candidate"]==curated.CANDIDATES[0]])) for split in ("dev","test")} for policy in prepare.POLICIES}
    summary=dict(status="passed",fits=len(rows),tested_fits=len(rows),duration_policy=matrix["duration_policy"],formula=targets.FORMULA,
        seasons=matrix["seasons"],source_stints=matrix["source_stints"],retained_stints=matrix["retained_stints"],
        comparisons=comparisons,recommended=recommended,paired_game_intervals=paired,constant_baseline=constants,
        selection="Common DEV outcome BCE, ties included; no TEST model or threshold selection",
        accuracy="Decisive accuracy excludes ties; all-stint accuracy includes ties using fixed 0.5 decision boundary",
        duration_input=False)
    base.write_json(root/"summary.json",summary)
    pd.DataFrame(groups).to_csv(root/"all_candidates.csv",index=False)
    pd.DataFrame(comparisons).to_csv(root/"comparison.csv",index=False)
    pd.DataFrame(duration_rows).to_csv(root/"duration_buckets.csv",index=False)
    pd.DataFrame(calibration_rows).to_csv(root/"calibration_bins.csv",index=False)
    per_seed=[dict(kind=r["kind"],policy=r["policy"],candidate=r["candidate"],family=r["family"],seed=r["seed"],best_epoch=r["metrics"]["best_epoch"],**r["test"]) for r in rows]
    pd.DataFrame(per_seed).to_csv(root/"per_seed.csv",index=False)
    plots(root,rows,comparisons,selection)
    lines=["# Soft-label experiment on stints strictly longer than 20 seconds","",
        f"**{matrix['retained_stints']:,} / {matrix['source_stints']:,} stints**, seasons 2023–24 through 2025–26. Same original whole-game random and chronological memberships; train-only normalization is refitted on retained training profiles. Fixed 120 previous-season player features, batch size 1024, three fit seeds (42–44).","",
        "Soft target: **sigmoid((H − A) / sqrt(1 + H + A + t))**, with **t in minutes** and fixed coefficients a=b=c=1. The matched outcome target is 1 / 0.5 / 0 for home win / tie / home loss. Points and realized duration construct labels only; model inputs remain fixed lineup player statistics. No identity embeddings or duration feature is added.","",
        "All **84 fits** were frozen globally before TEST inference. Paired variants use identical initial model states, home-bias initialization and minibatch shuffle seeds. Both optimize equal-stint BCE; only training targets differ. Neural matrix L2 stays .001. Linear L2 is selected among .0001, .001, .01, .1, 1 independently for each variant on the same **common outcome DEV BCE**, which also selects epochs and model families. Training losses against different targets are not directly used to rank the two approaches.","",
        "| Split | Model | Outcome-trained test BCE | Soft-trained test BCE | Change | Outcome decisive accuracy | Soft decisive accuracy | Soft all-stint accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in comparisons:
        lines.append(f"| {POLICY_LABELS[row['policy']]} | {LABELS[row['family']]} | {row['outcome_bce']:.6f} | {row['soft_bce']:.6f} | {row['bce_change']:+.6f} | {100*row['outcome_decisive_accuracy']:.2f}% | {100*row['soft_decisive_accuracy']:.2f}% | {100*row['soft_all_stint_accuracy']:.2f}% |")
    lines += ["","**Observed result:** outcome labels win the common DEV comparison under both split policies. All six soft-trained family/policy groups have slightly worse mean outcome TEST BCE than their matched outcome-trained controls. Chronological paired game intervals include zero for every family, so these differences do not establish a stable advantage or disadvantage. This experiment provides no evidence to replace the existing outcome labels with the fixed soft formula.","",
        "All BCE values in the table use the same observed outcome targets; lower is better. Accuracy uses a fixed 0.5 boundary. Decisive accuracy excludes ties; all-stint accuracy includes them, with exact 0.5 predicting a tie. BCE includes all ties. Means are over three fits; chronological fit seeds share one test partition.","","## DEV-selected candidates","",
        "| Split | Training target | DEV-selected model | Dev outcome BCE | Test outcome BCE | Test decisive accuracy | Test all-stint accuracy |","| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for policy in prepare.POLICIES:
        for kind in targets.KINDS:
            row=recommended[policy][kind]
            lines.append(f"| {POLICY_LABELS[policy]} | {kind} | {LABELS[row['family']]} | {row['dev_bce']:.6f} | {row['test_bce']:.6f} | {100*row['test_decisive_accuracy']:.2f}% | {100*row['test_all_stint_accuracy']:.2f}% |")
        lines += ["",f"Overall DEV target choice for {POLICY_LABELS[policy]}: **{recommended[policy]['overall_dev_choice']}**.",""]
    lines += ["## Chronological paired game uncertainty","",
        "Soft-trained minus outcome-trained common outcome BCE, resampling held-out games 2,000 times. Losses are averaged over the three fit seeds before paired game resampling. These intervals condition on the fitted models and DEV choices; they do not include training-data uncertainty.","",
        "| Model | Mean change | 95% paired game interval |","| --- | ---: | ---: |"]
    for family,interval in paired["chronological_game"].items():
        lines.append(f"| {LABELS[family]} | {interval['mean']:+.6f} | [{interval['lower95']:+.6f}, {interval['upper95']:+.6f}] |")
    lines += ["","![Matched target comparison](target_comparison.png)","","![Common dev outcome loss](dev_loss_curves.png)","",
        "## Interpretation","",
        "The formula is an experimental smoothed advantage score, not an established calibrated home-win probability. A tie gets 0.5, and higher total points or longer time soften a fixed margin. Neither soft labels nor an above-20-second cutoff eliminate outcome noise. A lower BCE against formula labels alone would show agreement with the formula, not improved win prediction. The common outcome metric and original outcome targets are therefore retained for evaluation.","",
        "The single model score does not separately identify win, tie and loss probabilities. Calibration bins compare predicted scores with observed mean outcome credit (wins plus half ties), not outright-win frequency. Fixed-column, fixed-L2 neural results do not establish the best possible regularization for the softer target. The cohort has been used in prior experiments, so this is not untouched external validation. This run uses three seasons, not the earlier six-season cohort.","",
        "[All candidates](all_candidates.csv) · [Per-seed scores](per_seed.csv) · [Duration buckets](duration_buckets.csv) · [Calibration bins](calibration_bins.csv) · [Machine-readable summary](summary.json)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=runner.OUTPUT)
    result=run(parser.parse_args().run_root)
    print(dict(status=result["status"],fits=result["fits"],recommended=result["recommended"]))
