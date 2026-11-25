"""Dev-selected tie-band evaluation of frozen one-score stint models."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.stints_unfiltered_bce import train as base
from . import train
from .model import model_class


HERE=Path(__file__).resolve().parent
RUN_ROOT=HERE/"outputs/feature_comparison"
OUTPUT=HERE/"outputs/tie_aware_accuracy"
GRID=np.linspace(0.,.5,101)
FAMILIES=("linear_additive","nonlinear_additive","interaction_mlp")
CLASS_NAMES=("away_win","tie","home_win")


def probabilities(logits):
    values=np.asarray(logits,np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Require finite 1D logits")
    return np.exp(-np.logaddexp(0.,-values))


def predict_classes(probability,tau):
    p=np.asarray(probability,np.float64)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not 0<=tau<=.5:
        raise ValueError("Require probabilities and a tie half-width between zero and 0.5")
    return np.where(p<.5-tau,0,np.where(p>.5+tau,2,1)).astype(np.int64)


def score(logits,target,tau):
    p=probabilities(logits)
    y=np.asarray(target,np.float64)
    if y.shape!=p.shape or not np.isin(y,(0.,.5,1.)).all():raise ValueError("Invalid outcome-credit targets")
    actual=(2*y).astype(np.int64)
    prediction=predict_classes(p,tau)
    confusion=np.bincount(3*actual+prediction,minlength=9).reshape(3,3)
    support=confusion.sum(1)
    predicted=confusion.sum(0)
    recall=[float(confusion[i,i]/support[i]) if support[i] else None for i in range(3)]
    precision=[float(confusion[i,i]/predicted[i]) if predicted[i] else None for i in range(3)]
    decisive=actual!=1
    binary=(p>.5).astype(np.int64)
    original=float(np.mean(binary[decisive]==y[decisive])) if decisive.any() else None
    band_decisive=float(np.mean(prediction[decisive]==actual[decisive])) if decisive.any() else None
    return dict(examples=len(y),all_stint_accuracy=float(np.trace(confusion)/len(y)),
        original_decisive_accuracy=original,band_decisive_accuracy=band_decisive,
        tie_recall=recall[1],tie_precision=precision[1],macro_recall=float(np.mean([v for v in recall if v is not None])),
        actual_class_counts=support.tolist(),predicted_class_counts=predicted.tolist(),class_order=list(CLASS_NAMES),
        class_recall=recall,class_precision=precision,confusion=confusion.tolist(),
        tie_fraction=float((actual==1).mean()),predicted_tie_fraction=float((prediction==1).mean()),
        always_away_accuracy=float((actual==0).mean()),always_tie_accuracy=float((actual==1).mean()),
        always_home_accuracy=float((actual==2).mean()),credit_mse=float(np.square(p-y).mean()),
        all_stint_bce=base.metrics(logits,y)["bce"])


def select_threshold(dev_fits,grid=GRID):
    """One common half-width per fixed model/count/policy; use dev outcomes only."""
    grid=np.asarray(grid,np.float64)
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or np.any((grid<0)|(grid>.5)):
        raise ValueError("Invalid threshold grid")
    grid=np.unique(grid)
    values=[]
    for tau in grid:
        per_fit=[score(logits,target,float(tau))["all_stint_accuracy"] for logits,target in dev_fits]
        values.append(float(np.mean(per_fit)))
    optimum=max(values)
    selected=int(np.flatnonzero(np.asarray(values)>=optimum-1e-12)[0])
    return dict(tau=float(grid[selected]),mean_dev_all_stint_accuracy=values[selected],
                grid=[dict(tau=float(tau),mean_dev_all_stint_accuracy=value) for tau,value in zip(grid,values)])


def verify_lock(root):
    lock=base.read_json(root/"frozen_models.json")
    if lock.get("all_models_frozen_before_test") is not True:raise ValueError("Original model comparison must be frozen")
    for key in ("files_sha256","code_sha256"):
        for path,expected in lock[key].items():
            if base.digest(Path(path))!=expected:raise ValueError("An original frozen artifact or source changed")
    return lock


def dev_predictions(data_dir,run_dir,selection_manifest):
    record=base.read_json(run_dir/"config.json")
    spec=train.feature_spec(selection_manifest,record["feature_count"])
    cache=train.load_data(data_dir,spec,splits=("dev",))
    saved=torch.load(run_dir/"best.pt",weights_only=True,map_location="cpu")
    model=model_class(record["model_family"])(**saved["model_config"])
    if record["model_family"]=="linear_additive":model=model.double()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    profiles=cache["profiles"].double() if record["model_family"]=="linear_additive" else cache["profiles"]
    logits=base.predict_logits(model,profiles,cache["tensors"]["dev"],record["suite_config"]["batch_size"])
    target=cache["partitions"]["dev"]["target"]
    if abs(base.metrics(logits,target)["bce"]-base.read_json(run_dir/"metrics.json")["dev"]["model"]["bce"])>1e-10:
        raise ValueError("Frozen dev predictions do not reproduce the selected model")
    return logits,target


def run(run_root=RUN_ROOT,output_dir=OUTPUT):
    root,output=Path(run_root).resolve(),Path(output_dir).resolve()
    if output==root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Keep metric diagnostics separate from frozen model outputs")
    torch.set_num_threads(2)
    verify_lock(root)
    matrix=base.read_json(root/"matrix.json")
    chosen=base.read_json(root/"dev_selection.json")
    dev_scores,thresholds,groups,files={},{},[],{}
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            for family in FAMILIES:
                candidate=chosen["policies"][policy]["linear_penalty_by_count"][str(count)]["candidate"] if family=="linear_additive" else family
                key=f"{policy}/features_{count}/{family}"
                fits=[]
                for seed in matrix["seeds"]:
                    directory=root/policy/f"features_{count}"/candidate/f"seed_{seed}"
                    data=Path(matrix["data_dir"])/policy/f"seed_{seed}"
                    logits,target=dev_predictions(data,directory,matrix["selection_manifest"])
                    fits.append((logits,target))
                    for name in ("best.pt","config.json"):
                        path=directory/name
                        files[str(path)]=base.digest(path)
                selected=select_threshold(fits)
                thresholds[key]=selected|dict(policy=policy,feature_count=count,model_family=family,candidate=candidate)
                dev_scores[key]=[score(z,y,selected["tau"]) for z,y in fits]
                groups.append((key,policy,count,family,candidate))
    protocol=dict(task="Three-way accuracy from a heuristic band around an outcome-credit score; not a calibrated tie probability.",
        selection="Maximize mean dev all-stint accuracy across seeds; ties within 1e-12 prefer smaller tau.",
        prediction="away if p < 0.5-tau; home if p > 0.5+tau; tie otherwise",
        grid=GRID.tolist(),model_count_penalty_choices="Unchanged from original dev_selection.json",
        original_model_lock_sha256=base.digest(root/"frozen_models.json"),
        original_dev_selection_sha256=base.digest(root/"dev_selection.json"),
        evaluator_sha256=base.digest(Path(__file__)),thresholds=thresholds,files_sha256=files,
        thresholds_frozen_before_new_test_metrics=True)
    output.mkdir(parents=True,exist_ok=True)
    threshold_path=output/"thresholds.json"
    if threshold_path.exists() and base.read_json(threshold_path)!=protocol:
        raise ValueError("Existing threshold protocol differs; choose a fresh output directory")
    if not threshold_path.exists():base.write_json(threshold_path,protocol)
    threshold_hash=base.digest(threshold_path)
    # No test predictions or targets are opened until every threshold is saved.
    rows=[]
    for key,policy,count,family,candidate in groups:
        per_fit=[]
        for seed,dev_score in zip(matrix["seeds"],dev_scores[key]):
            directory=root/policy/f"features_{count}"/candidate/f"seed_{seed}"
            with np.load(directory/"test_predictions.npz",allow_pickle=False) as archive:
                logits,target,indices=(archive[name] for name in ("logits","target","row_indices"))
            with np.load(Path(matrix["data_dir"])/policy/f"seed_{seed}/test.npz",allow_pickle=False) as archive:
                if not np.array_equal(indices,archive["row_indices"]) or not np.array_equal(target,archive["target"]):
                    raise ValueError("Saved test predictions differ from frozen membership")
            test_score=score(logits,target,thresholds[key]["tau"])
            per_fit.append(dict(seed=seed,dev=dev_score,test=test_score))
        row=dict(policy=policy,feature_count=count,model_family=family,candidate=candidate,
                 tau=thresholds[key]["tau"],fits=per_fit)
        for split in ("dev","test"):
            for metric in ("all_stint_accuracy","original_decisive_accuracy","band_decisive_accuracy","tie_recall","tie_precision",
                           "macro_recall","tie_fraction","predicted_tie_fraction","always_away_accuracy","always_tie_accuracy",
                           "always_home_accuracy","credit_mse","all_stint_bce"):
                values=[fit[split][metric] for fit in per_fit if fit[split][metric] is not None]
                row[f"{split}_{metric}"]=float(np.mean(values)) if values else None
        rows.append(row)
    if base.digest(threshold_path)!=threshold_hash:raise ValueError("Thresholds changed during test evaluation")
    verify_lock(root)
    summary=dict(protocol=protocol,groups=rows,original_recommendations=chosen["policies"],
        credit_mse_definition="mean((sigmoid(logit)-outcome_credit)**2); not a three-class Brier score",
        limitations="Previously explored cohort. A scalar credit score does not identify P(tie). A tau of zero and zero tie recall can be optimal under all-stint accuracy.")
    base.write_json(output/"summary.json",summary)
    pd.DataFrame([{k:v for k,v in row.items() if k!="fits"} for row in rows]).to_csv(output/"comparison.csv",index=False)
    percent=lambda value:"undefined" if value is None else f"{100*value:.2f}%"
    lines=["# Accuracy including tied stints","",
        "Ties already contribute to training BCE with target0.5. The former accuracy measures only decisive stints because its decision rule predicts home or away. "
        "This report adds three-way accuracy on ALL stints using a dev-selected tie-band heuristic. It does not retrain or reselect a model, feature count, or linear penalty.","",
        "Predict away when p <0.5−tau, home when p >0.5+tau, and tie otherwise. "
        "One common tau per policy/count/model family maximizes mean dev all-stint accuracy across the three frozen fits on a predeclared 0..0.5 grid with step0.005. "
        "Equal accuracies within1e-12 prefer the smaller tau. All18 thresholds freeze before reading test predictions for this metric.","",
        "The output p estimates expected home outcome credit, ideally P(home win)+0.5P(tie). "
        "A value near0.5 does not distinguish an actual tie from balanced win/loss probabilities. "
        "Thus the band is a classification heuristic, not a recovered tie probability.","",
        "| Split | Features | Model | Tau | Original decisive accuracy | ALL-stint accuracy | Tie recall | Tie precision | Predicted ties | Actual ties |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['policy']} | {row['feature_count']} | {row['model_family']} | {row['tau']:.3f} | {percent(row['test_original_decisive_accuracy'])} | {percent(row['test_all_stint_accuracy'])} | {percent(row['test_tie_recall'])} | {percent(row['test_tie_precision'])} | {percent(row['test_predicted_tie_fraction'])} | {percent(row['test_tie_fraction'])} |")
    lines += ["","Values average the three per-fit percentages. Tie recall means the fraction of actual ties predicted as tie. "
        "Tie precision means the fraction of predicted ties that were actual ties; it is undefined if none are predicted. "
        "Macro recall averages away/tie/home recall. Confusion matrices, class counts, unchanged decisive accuracy, "
        "accuracy on decisive rows under the tie band, all-stint BCE and outcome-credit MSE are saved in summary.json.","",
        "## Always-one-class references","","| Split | Always home | Always away | Always tie |","| --- | ---: | ---: | ---: |"]
    for policy in matrix["policies"]:
        row=next(row for row in rows if row["policy"]==policy)
        lines.append(f"| {policy} | {percent(row['test_always_home_accuracy'])} | {percent(row['test_always_away_accuracy'])} | {percent(row['test_always_tie_accuracy'])} |")
    lines += ["","These percentages use ALL stints and are not directly comparable to the old decisive-only accuracy. "
        "Zero tie recall is a valid possible outcome of the dev selection rule; this is evidence about the present one-score model and objective, "
        "not a reason to tune the band on test. Explicit, separately calibrated win/tie/loss probabilities require a different model output or additional assumptions.","",
        "[Frozen dev thresholds](thresholds.json) · [Full class metrics and confusion matrices](summary.json) · [Comparison CSV](comparison.csv)",""]
    (output/"RESULTS.md").write_text("\n".join(lines))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=RUN_ROOT)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    args=parser.parse_args()
    result=run(args.run_root,args.output_dir)
    print({"groups":len(result["groups"]),"thresholds_frozen_before_test":True})
