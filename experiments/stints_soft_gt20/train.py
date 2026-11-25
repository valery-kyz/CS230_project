"""Use common outcome BCE for selection while changing only training targets."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from experiments.stints_unfiltered_bce import train as base
from experiments.stints_curated_features import train as curated
from experiments.stints_curated_features.model import model_class,LinearAdditive
from . import targets


def load_data(directory,spec,kind,*,splits=("train","dev")):
    if kind not in targets.KINDS:raise ValueError("Unknown label kind")
    cache=curated.load_data(directory,spec,splits=splits)
    cache["label_kind"]=kind
    cache["labels"]={split:targets.load(directory,split,cache["partitions"][split]) for split in splits}
    cache["training_targets"]={split:values["soft_target" if kind=="soft" else "outcome_target"] for split,values in cache["labels"].items()}
    return cache


def bce(logits,label):
    z,y=np.asarray(logits,np.float64),np.asarray(label,np.float64)
    if z.shape!=y.shape or z.ndim!=1 or not len(z) or not np.isfinite(z).all() or not np.isfinite(y).all() or ((y<0)|(y>1)).any():
        raise ValueError("Invalid continuous BCE inputs")
    return float(np.mean(np.logaddexp(0.,z)-y*z))


def stamp(output,cache,candidate,config,seed,initial_hash):
    curated._stamp(output,cache,candidate,config,seed)
    record=base.read_json(output/"config.json")
    record.update(label_kind=cache["label_kind"],soft_label_formula=targets.FORMULA,
        loss=f"equal-stint BCE against {cache['label_kind']} training targets; weight-matrix L2",
        checkpoint_metric="dev_bce",checkpoint_metric_definition="Common outcome BCE with labels 0 / 0.5 / 1 for both variants",
        initial_state_sha256=initial_hash,initial_home_bias="Common TRAIN outcome-credit prior for matched initialization",
        label_sha256={f"{split}_labels.npz":base.digest(cache["directory"]/f"{split}_labels.npz") for split in ("train","dev")},
        context_features=[],duration_usage="Labels only; model inputs remain fixed player features")
    base.write_json(output/"config.json",record)


def check_completed(directory,output,spec,candidate,config,seed,kind):
    measured=curated.check_completed(directory,output,spec,candidate,config,seed)
    record=base.read_json(Path(output)/"config.json")
    if record.get("label_kind")!=kind or record.get("soft_label_formula")!=targets.FORMULA:
        raise ValueError("Label experiment differs")
    if record["label_sha256"]!={f"{split}_labels.npz":base.digest(Path(directory)/f"{split}_labels.npz") for split in ("train","dev")}:
        raise ValueError("Training labels changed")
    return measured


def fit_neural(cache,output,candidate,config,seed):
    neural=curated.neural_config(config,seed,candidate,cache["spec"]["feature_count"])
    torch.manual_seed(seed)
    initial=model_class(candidate)(**neural["model_config"],dropout=0.)
    prior=float(cache["partitions"]["train"]["target"].mean())
    with torch.no_grad():initial.home_bias.fill_(math.log(prior/(1-prior)))
    initial_hash=curated.state_hash(initial)
    # Raw targets stay outcome labels for prior, history, metrics and selection.
    # Only the tensor consumed by the optimization loss gets the soft targets.
    tensors={name:dict(values) for name,values in cache["tensors"].items()}
    tensors["train"]["target"]=torch.from_numpy(cache["training_targets"]["train"])
    data=(cache["profiles"],cache["manifest"],cache["preprocessing"],cache["partitions"]["train"],cache["partitions"]["dev"],tensors["train"],tensors["dev"])
    base.run(cache["directory"],output,neural,dataset=data,model_class=model_class(candidate))
    # The shared trainer monitors outcome BCE. For soft training it is not the
    # optimization objective; remove that derived column rather than mislabel it.
    if cache["label_kind"]=="soft":
        frame=pd.read_csv(output/"history.csv").drop(columns=["train_objective"])
        frame.to_csv(output/"history.csv",index=False)
    stamp(output,cache,candidate,config,seed,initial_hash)
    add_target_metrics(cache,output)


def fit_linear(cache,output,candidate,config,seed,design):
    torch.set_num_threads(config["threads"])
    torch.manual_seed(seed)
    model=LinearAdditive(cache["spec"]["feature_count"]).double()
    prior=float(cache["partitions"]["train"]["target"].mean())
    with torch.no_grad():model.home_bias.fill_(math.log(prior/(1-prior)))
    initial_hash=curated.state_hash(model)
    l2=curated.LINEAR[candidate]
    target=torch.as_tensor(cache["training_targets"]["train"],dtype=torch.float64)
    optimizer=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=config["lbfgs_max_iter"],
        tolerance_grad=config["lbfgs_gradient_tolerance"]*.01,tolerance_change=1e-13,history_size=30,line_search_fn="strong_wolfe")
    calls=0
    def objective():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        logits=model.scorer(design["train"]).squeeze(-1)+model.home_bias
        loss=F.binary_cross_entropy_with_logits(logits,target)+.5*l2*model.scorer.weight.square().sum()
        loss.backward();calls+=1
        return loss
    def measure(epoch,eligible):
        row=dict(epoch=epoch,checkpoint_eligible=eligible)
        with torch.no_grad():
            for split in ("train","dev"):
                z=(model.scorer(design[split]).squeeze(-1)+model.home_bias).numpy()
                score=base.metrics(z,cache["partitions"][split]["target"])
                row.update({f"{split}_{key}":score[key] for key in ("bce","decisive_accuracy")})
                row[f"{split}_target_bce"]=bce(z,cache["training_targets"][split])
        row["train_l2_penalty"]=float(.5*l2*model.scorer.weight.detach().square().sum())
        row["train_objective"]=row["train_target_bce"]+row["train_l2_penalty"]
        return row
    started=time.monotonic();history=[measure(0,False)]
    gradient=math.inf
    for attempt in range(2):
        optimizer.step(objective);objective()
        gradient=max(float(p.grad.abs().max()) for p in model.parameters())
        if gradient<=config["lbfgs_gradient_tolerance"]:break
    if gradient>config["lbfgs_gradient_tolerance"]:raise ValueError(f"Unconverged linear baseline: {gradient}")
    history.append(measure(1,True))
    output.mkdir(parents=True,exist_ok=True)
    training=dict(seed=seed,l2=l2,optimizer="float64 LBFGS, strong Wolfe")
    record=dict(training=training,model_config=model.config,data_dir=str(cache["directory"]),input_sha256=cache["input_sha256"],
        parameter_count=sum(p.numel() for p in model.parameters()),checkpoint_metric="dev_bce",test_used_during_training=False)
    base.write_json(output/"config.json",record)
    stamp(output,cache,candidate,config,seed,initial_hash)
    torch.save(dict(model_config=model.config,state_dict=model.state_dict(),epoch=1,train_prior=prior,
        feature_names=cache["manifest"]["feature_names"],preprocessing=cache["preprocessing"],training=training,
        input_sha256=cache["input_sha256"],checkpoint_metric="dev_bce"),output/"best.pt")
    with (output/"history.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    result=dict(best_epoch=1,last_epoch=1,test_evaluated=False,elapsed_seconds=time.monotonic()-started,
        converged=True,gradient_inf_norm=gradient,objective_evaluations=calls)
    with torch.no_grad():
        for split in ("train","dev"):
            z=(model.scorer(design[split]).squeeze(-1)+model.home_bias).numpy()
            result[split]=dict(model=base.metrics(z,cache["partitions"][split]["target"]),
                constant_baseline=base.metrics(np.full(len(z),math.log(prior/(1-prior))),cache["partitions"][split]["target"]))
    base.write_json(output/"metrics.json",result)
    add_target_metrics(cache,output)
    print(f"{cache['label_kind']}/{candidate} seed={seed} dev={result['dev']['model']['bce']:.6f} gradient={gradient:.2g}",flush=True)


def restore(output):
    record=base.read_json(output/"config.json")
    saved=torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    model=model_class(record["model_family"])(**saved["model_config"])
    if record["model_family"]=="linear_additive":model=model.double()
    model.load_state_dict(saved["state_dict"]);model.eval()
    return model,record,saved


def add_target_metrics(cache,output):
    model,_,_=restore(output)
    profiles=cache["profiles"].double() if isinstance(model,LinearAdditive) else cache["profiles"]
    result=base.read_json(output/"metrics.json")
    for split in ("train","dev"):
        logits=base.predict_logits(model,profiles,cache["tensors"][split],1024)
        result[split]["soft_formula_bce"]=bce(logits,cache["labels"][split]["soft_target"])
        result[split]["training_target_bce"]=bce(logits,cache["training_targets"][split])
    base.write_json(output/"metrics.json",result)
