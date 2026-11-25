"""Fit train/dev models on frozen curated columns of game-disjoint data."""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from .model import LinearAdditive,model_class


HERE=Path(__file__).resolve().parent
LINEAR={"linear_l2_1e-04":.0001,"linear_l2_1e-03":.001,"linear_l2_1e-02":.01,
        "linear_l2_1e-01":.1,"linear_l2_1e+00":1.}
CANDIDATES=(*LINEAR,"nonlinear_additive","interaction_mlp")
DEFAULTS=dict(epochs=100,batch_size=1024,learning_rate=.001,l2=.001,patience=12,
              min_delta=.0001,threads=2,lbfgs_max_iter=500,lbfgs_gradient_tolerance=1e-6)


def configuration(values=None):
    values=dict(values or {})
    if set(values)-set(DEFAULTS):raise ValueError("Unknown curated training setting")
    config=DEFAULTS|values
    for key in ("epochs","batch_size","patience","threads","lbfgs_max_iter"):
        if isinstance(config[key],bool) or not isinstance(config[key],int) or config[key]<1:
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate","l2","min_delta","lbfgs_gradient_tolerance"):
        if isinstance(config[key],bool) or not math.isfinite(config[key]) or config[key]<0:
            raise ValueError(f"Invalid {key}")
    if config["learning_rate"]==0 or config["lbfgs_gradient_tolerance"]==0:
        raise ValueError("Require positive learning rate and convergence tolerance")
    return config


def family(candidate):
    return "linear_additive" if candidate in LINEAR else candidate


def feature_spec(path,count):
    path=Path(path).resolve()
    document=base.read_json(path)
    original=document["original_feature_names"]
    selected=document["feature_sets"][str(count)]
    if (len(original)!=507 or len(set(original))!=507 or len(selected)!=count
            or len(set(selected))!=count or not set(selected)<=set(original)):
        raise ValueError("Invalid curated feature specification")
    indices=[original.index(name) for name in selected]
    return dict(path=str(path),sha256=base.digest(path),document=document,
                feature_names=selected,indices=indices,feature_count=count)


def subset_preprocessing(state,names,indices):
    result=dict(state)
    result["feature_names"]=list(names)
    for key in ("impute_values","centers","scales","observed_counts","missing_counts"):
        result[key]=[state[key][i] for i in indices]
    for key in ("binary_features","constant_features","all_missing_features"):
        result[key]=[name for name in state[key] if name in names]
    for key in ("fixed_ranges","clipping_bounds"):
        result[key]={name:value for name,value in state[key].items() if name in names}
    return result


def load_data(directory,spec,*,splits=("train","dev")):
    directory=Path(directory).resolve()
    values,manifest,state=base.load_profiles(directory)
    if manifest["feature_names"]!=spec["document"]["original_feature_names"]:
        raise ValueError("Selection feature order and parent inputs differ")
    if manifest.get("feature_timing")!="previous_season_regular_season":
        raise ValueError("Require previous-season player statistics")
    values=np.ascontiguousarray(values[:,spec["indices"]])
    selected_manifest=dict(manifest,feature_count=spec["feature_count"],feature_names=spec["feature_names"])
    state=subset_preprocessing(state,spec["feature_names"],spec["indices"])
    partitions={split:base.load_partition(directory,split,len(values)) for split in splits}
    base.ensure_disjoint(*partitions.values())
    return dict(directory=directory,profiles=torch.from_numpy(values),manifest=selected_manifest,
        preprocessing=state,partitions=partitions,tensors={k:base.tensor_partition(v) for k,v in partitions.items()},
        input_sha256=base.provenance(directory),spec=spec)


def neural_config(config,seed,candidate,width):
    if candidate not in ("nonlinear_additive","interaction_mlp"):
        raise ValueError("Expected a neural candidate")
    architecture=dict(feature_count=width,encoder_hidden_dim=64,embedding_dim=32)
    if candidate=="interaction_mlp":architecture["head_hidden_dims"]=[64,32]
    return {k:config[k] for k in ("epochs","batch_size","learning_rate","l2","patience","min_delta","threads")}|dict(
        seed=seed,dropout=0.,device="cpu",model_config=architecture,
        plot_title=f"{candidate.replace('_',' ')} · {width} player features")


def state_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _stamp(output,cache,candidate,config,seed):
    record=base.read_json(output/"config.json")
    record.update(candidate=candidate,model_family=family(candidate),feature_count=cache["spec"]["feature_count"],
        selected_feature_names=cache["spec"]["feature_names"],selected_feature_indices=cache["spec"]["indices"],
        selection_manifest=cache["spec"]["path"],selection_manifest_sha256=cache["spec"]["sha256"],
        feature_selection_scope="chronological training player profiles only; no outcome-based selection",
        feature_timing="previous_season_regular_season",sample_unit="stint",split_unit="whole_game",
        suite_config=config,suite_seed=seed)
    base.write_json(output/"config.json",record)


def check_completed(directory,output,spec,candidate,config,seed):
    record=base.read_json(output/"config.json")
    measured=base.read_json(output/"metrics.json")
    if (record.get("candidate")!=candidate or record.get("suite_config")!=config
            or record.get("suite_seed")!=seed or record.get("selection_manifest_sha256")!=spec["sha256"]
            or record.get("selected_feature_names")!=spec["feature_names"]
            or record.get("input_sha256")!=base.provenance(directory)
            or record.get("checkpoint_metric")!="dev_bce"
            or record.get("test_used_during_training") is not False
            or not isinstance(measured.get("test_evaluated"),bool)):
        raise ValueError("Completed curated-feature fit differs from requested inputs or settings")
    return measured


def fit_neural(cache,output,candidate,config,seed):
    neural=neural_config(config,seed,candidate,cache["spec"]["feature_count"])
    data=(cache["profiles"],cache["manifest"],cache["preprocessing"],cache["partitions"]["train"],
          cache["partitions"]["dev"],cache["tensors"]["train"],cache["tensors"]["dev"])
    base.run(cache["directory"],output,neural,dataset=data,model_class=model_class(candidate))
    _stamp(output,cache,candidate,config,seed)
    # Exact unchanged full-input control checks the injected-dataset path.
    if candidate=="interaction_mlp" and cache["spec"]["feature_count"]==507 and config==DEFAULTS:
        policy=cache["directory"].parent.name
        old=HERE.parent/f"stints_game_split_vq32/outputs/game_split_batch1024/{policy}/seed_{seed}/continuous"
        if (old/"best.pt").exists():
            a=torch.load(output/"best.pt",weights_only=True,map_location="cpu")
            b=torch.load(old/"best.pt",weights_only=True,map_location="cpu")
            if a["epoch"]!=b["epoch"] or any(not torch.equal(value,b["state_dict"][name]) for name,value in a["state_dict"].items()):
                raise ValueError("Full-507 interaction control did not reproduce the earlier model")
            record=base.read_json(output/"config.json")|dict(full_507_control_reproduced=True,reference_checkpoint_sha256=base.digest(old/"best.pt"))
            base.write_json(output/"config.json",record)


def mean_design(profiles,partition,batch_size=2048):
    """Construct only the linear predictor matrix, in float64 without padding."""
    profiles=profiles.to(torch.float64)
    output=[]
    for first in range(0,len(partition["target"]),batch_size):
        home=profiles[partition["home_indices"][first:first+batch_size]].mean(1)
        away=profiles[partition["away_indices"][first:first+batch_size]].mean(1)
        output.append(home-away)
    return torch.cat(output)


def fit_linear(cache,output,candidate,config,seed,design=None):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError("Use a fresh linear fit directory")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(seed)
    l2=LINEAR[candidate]
    design=design or {name:mean_design(cache["profiles"],partition) for name,partition in cache["partitions"].items()}
    target=torch.as_tensor(cache["partitions"]["train"]["target"],dtype=torch.float64)
    prior=float(cache["partitions"]["train"]["target"].mean())
    model=LinearAdditive(cache["spec"]["feature_count"]).double()
    with torch.no_grad():model.home_bias.fill_(math.log(prior/(1-prior)))
    initial_hash=state_hash(model)
    optimizer=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=config["lbfgs_max_iter"],
        tolerance_grad=config["lbfgs_gradient_tolerance"]*.01,tolerance_change=1e-13,
        history_size=30,line_search_fn="strong_wolfe")
    calls=0
    def objective():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        logits=model.scorer(design["train"]).squeeze(-1)+model.home_bias
        loss=F.binary_cross_entropy_with_logits(logits,target)+.5*l2*model.scorer.weight.square().sum()
        loss.backward()
        calls+=1
        return loss
    def measure(epoch,eligible):
        first_parameter=next(model.parameters())
        row=dict(epoch=epoch,optimizer_steps=int(optimizer.state.get(first_parameter,{}).get("n_iter",0)),checkpoint_eligible=eligible)
        with torch.no_grad():
            for name in ("train","dev"):
                logits=(model.scorer(design[name]).squeeze(-1)+model.home_bias).numpy()
                score=base.metrics(logits,cache["partitions"][name]["target"])
                row.update({f"{name}_{key}":score[key] for key in ("bce","decisive_accuracy")})
        row["train_l2_penalty"]=float(.5*l2*model.scorer.weight.detach().square().sum())
        row["train_objective"]=row["train_bce"]+row["train_l2_penalty"]
        return row
    started=time.monotonic()
    history=[measure(0,False)]
    optimizer.step(objective)
    objective()
    gradient_inf=max(float(parameter.grad.abs().max()) for parameter in model.parameters())
    if gradient_inf>config["lbfgs_gradient_tolerance"]:
        optimizer.step(objective)
        objective()
        gradient_inf=max(float(parameter.grad.abs().max()) for parameter in model.parameters())
    if gradient_inf>config["lbfgs_gradient_tolerance"]:
        raise ValueError(f"Linear baseline did not converge: gradient infinity norm {gradient_inf}")
    history.append(measure(1,True))
    output.mkdir(parents=True,exist_ok=True)
    training=dict(seed=seed,l2=l2,optimizer="float64 LBFGS, strong Wolfe",max_iter=config["lbfgs_max_iter"],
                  gradient_tolerance=config["lbfgs_gradient_tolerance"],threads=config["threads"],batch_size=config["batch_size"])
    record=dict(training=training,model_config=model.config,data_dir=str(cache["directory"]),
        input_sha256=cache["input_sha256"],parameter_count=sum(p.numel() for p in model.parameters()),
        initial_state_sha256=initial_hash,loss="equal-stint BCE plus 0.5*l2*sum(weight**2); unpenalized home bias",
        checkpoint_metric="dev_bce",checkpoint_selection="Converged train-objective solution; dev selects L2 across candidates",
        test_used_during_training=False,torch_version=str(torch.__version__))
    base.write_json(output/"config.json",record)
    _stamp(output,cache,candidate,config,seed)
    torch.save(dict(model_config=model.config,state_dict=model.state_dict(),epoch=1,train_prior=prior,
        feature_names=cache["manifest"]["feature_names"],preprocessing=cache["preprocessing"],training=training,
        input_sha256=cache["input_sha256"],checkpoint_metric="dev_bce",optimizer_steps=history[-1]["optimizer_steps"]),output/"best.pt")
    with (output/"history.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]))
        writer.writeheader();writer.writerows(history)
    measured=dict(best_epoch=1,last_epoch=1,test_evaluated=False,elapsed_seconds=time.monotonic()-started,
        converged=True,gradient_inf_norm=gradient_inf,objective_evaluations=calls,
        final_optimizer_steps=history[-1]["optimizer_steps"],best_optimizer_steps=history[-1]["optimizer_steps"])
    baseline_logit=math.log(prior/(1-prior))
    with torch.no_grad():
        for name in ("train","dev"):
            raw=cache["partitions"][name]
            logits=(model.scorer(design[name]).squeeze(-1)+model.home_bias).numpy()
            measured[name]=dict(model=base.metrics(logits,raw["target"]),
                constant_baseline=base.metrics(np.full(len(raw["target"]),baseline_logit),raw["target"]))
    base.write_json(output/"metrics.json",measured)
    print(f"linear {candidate} seed={seed} dev={measured['dev']['model']['bce']:.6f} gradient={gradient_inf:.2g}",flush=True)
    return measured


def evaluate_test(directory,output,selection_manifest):
    output=Path(output).resolve()
    record=base.read_json(output/"config.json")
    spec=feature_spec(selection_manifest,record["feature_count"])
    if spec["sha256"]!=record["selection_manifest_sha256"]:raise ValueError("Selection changed before evaluation")
    cache=load_data(directory,spec,splits=("test",))
    if cache["input_sha256"]!=record["input_sha256"]:raise ValueError("Evaluation inputs changed")
    before=base.digest(output/"best.pt")
    saved=torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    cls=model_class(record["model_family"])
    model=cls(**saved["model_config"])
    if record["model_family"]=="linear_additive":model=model.double()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    profiles=cache["profiles"].double() if record["model_family"]=="linear_additive" else cache["profiles"]
    raw=cache["partitions"]["test"]
    logits=base.predict_logits(model,profiles,cache["tensors"]["test"],record["suite_config"]["batch_size"])
    prior=saved["train_prior"]
    result=dict(model=base.metrics(logits,raw["target"]),
        constant_baseline=base.metrics(np.full(len(logits),math.log(prior/(1-prior))),raw["target"]),
        checkpoint_epoch=saved["epoch"])
    np.savez_compressed(output/"test_predictions.npz",logits=logits,target=raw["target"],row_indices=raw["row_indices"])
    base.write_json(output/"metrics.json",base.read_json(output/"metrics.json")|dict(test_evaluated=True,test=result))
    if base.digest(output/"best.pt")!=before:raise ValueError("Test evaluation modified a frozen checkpoint")
    return result
