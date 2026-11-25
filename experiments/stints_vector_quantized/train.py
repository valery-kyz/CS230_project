"""Fine-tune a frozen baseline initialization with a trainable prototype codebook."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from .model import QuantizedStintMLP


EXPERIMENT = Path(__file__).resolve().parent
DEFAULTS = dict(seed=42,epochs=100,batch_size=256,learning_rate=.001,patience=12,min_delta=.0001,
    threads=2,dropout=0.,l2=.001,num_prototypes=32,commitment=.25,vq_weight=1.)


def configuration(values=None):
    values = dict(values or {})
    if set(values)-set(DEFAULTS):
        raise ValueError("Unknown VQ training setting")
    config = DEFAULTS | values
    for name in ("seed","epochs","batch_size","patience","threads","num_prototypes"):
        value = config[name]
        if isinstance(value,bool) or not isinstance(value,int) or value < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    for name in ("learning_rate","min_delta","dropout","l2","commitment","vq_weight"):
        value = config[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name}")
    if config["learning_rate"] <= 0 or not 0 <= config["dropout"] < 1:
        raise ValueError("Require valid optimization settings")
    return config


def setup(config):
    torch.set_num_threads(config["threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])


def refresh_codes(model,profiles,optimizer):
    """Unused entries are reset using training vectors only, with fresh Adam state."""
    result = model.refresh_unused_codebook(profiles)
    changed = result.get("changed_rows",[])
    if changed:
        state = optimizer.state.get(model.codebook.weight,{})
        with torch.no_grad():
            for value in state.values():
                if isinstance(value,torch.Tensor) and value.shape == model.codebook.weight.shape:
                    value[changed] = 0
    return result


def run(data_dir,output_dir,parent_dir,config=None):
    config = configuration(config)
    directory,output,parent = [Path(path).resolve() for path in (data_dir,output_dir,parent_dir)]
    if any(output == path or output.is_relative_to(path) or path.is_relative_to(output) for path in (directory,parent)):
        raise ValueError("Keep VQ outputs separate from source data and checkpoints")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh VQ fit directory")
    setup(config)
    parent_path = parent/"best.pt"
    parent_hash = base.digest(parent_path)
    saved = torch.load(parent_path,weights_only=True,map_location="cpu")
    values,manifest,preprocessing = base.load_profiles(directory)
    hashes = base.provenance(directory)
    if (saved["input_sha256"] != hashes or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != preprocessing or saved["checkpoint_metric"] != "dev_bce"):
        raise ValueError("Baseline initialization and VQ data/preprocessing differ")
    train = base.load_partition(directory,"train",len(values))
    dev = base.load_partition(directory,"dev",len(values))
    base.ensure_disjoint(train,dev)
    tensors = {"train":base.tensor_partition(train),"dev":base.tensor_partition(dev)}
    profiles = torch.from_numpy(values)
    indices = np.unique(np.concatenate([train[side].reshape(-1) for side in ("home_indices","away_indices")]))
    training_profiles = profiles[indices]
    model_config = saved["model_config"] | dict(dropout=config["dropout"],num_prototypes=config["num_prototypes"],
        commitment=config["commitment"],vq_weight=config["vq_weight"])
    model = QuantizedStintMLP(**model_config)
    missing,unexpected = model.load_state_dict(saved["state_dict"],strict=False)
    if missing != ["codebook.weight"] or unexpected:
        raise ValueError("Unexpected baseline initialization mismatch")
    initial = model.initialize_codebook(training_profiles,seed=config["seed"])
    optimizer = torch.optim.Adam([
        {"params":[p for name,p in model.named_parameters() if name != "codebook.weight" and p.ndim>=2],
         "weight_decay":config["l2"]},
        {"params":[p for name,p in model.named_parameters() if name == "codebook.weight" or p.ndim<2],
         "weight_decay":0.}],lr=config["learning_rate"])
    output.mkdir(parents=True,exist_ok=True)
    record = dict(training=config,model_config=model_config,data_dir=str(directory),input_sha256=hashes,
        parent_checkpoint=str(parent_path),parent_checkpoint_sha256=parent_hash,parent_epoch=saved["epoch"],
        parent_selection="previously frozen config_02 selected by mean dev BCE",warm_start=True,
        uses_fixed_player_statistics=True,uses_player_ids=False,quantization="hard nearest codebook vector, straight-through encoder gradients",
        profile_count=config["num_prototypes"],profile_feature_count=model_config["embedding_dim"],
        codebook_initialization="K-means on distinct training-present player profiles only",
        unused_codes="reseed from training vectors after each epoch; reset corresponding Adam moments",
        training_profile_count=len(indices),training_profile_indices=indices.tolist(),initialization=initial,
        loss="equal-stint BCE + codebook MSE + 0.25 commitment MSE",checkpoint_metric="dev_bce",
        codebook_l2=False,l2="coupled Adam L2 on encoder/scorer matrix parameters only",
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        sample_unit="stint",context_features=[],duration_input=False,team_pooling="mean of five hard-quantized player vectors",
        test_used_during_training=False,torch_version=str(torch.__version__))
    base.write_json(output/"config.json",record)
    generator = torch.Generator().manual_seed(config["seed"])
    baseline_logit = math.log(saved["train_prior"]/(1-saved["train_prior"]))
    best,patience_best,stale,steps = math.inf,math.inf,0,0
    started,history = time.monotonic(),[]
    with (output/"history.csv").open("w",newline="") as stream:
        writer = None
        for epoch in range(config["epochs"]+1):
            auxiliary = []
            if epoch:
                model.train()
                order = torch.randperm(len(train["target"]),generator=generator)
                for batch in base.minibatches(order,config["batch_size"]):
                    optimizer.zero_grad(set_to_none=True)
                    logits = base.batch_logits(model,profiles,tensors["train"],batch)
                    bce = F.binary_cross_entropy_with_logits(logits,tensors["train"]["target"][batch])
                    quantization = model.quantization_loss
                    loss = bce+quantization
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite VQ training objective")
                    loss.backward()
                    optimizer.step()
                    auxiliary.append(float(quantization.detach()))
                    steps += 1
            model.eval()
            refresh = refresh_codes(model,training_profiles,optimizer)
            assignment,_ = model.encode_assignments(training_profiles)
            used = int(torch.unique(assignment).numel())
            if used != config["num_prototypes"]:
                raise ValueError(f"Only {used} training prototypes occupied after refreshing unused codes")
            row = dict(epoch=epoch,optimizer_steps=steps,train_vq_loss=float(np.mean(auxiliary)) if auxiliary else None,
                occupied_training_prototypes=used,codes_reseeded=len(refresh.get("changed_rows",[])))
            for name,raw in (("train",train),("dev",dev)):
                logits = base.predict_logits(model,profiles,tensors[name],config["batch_size"])
                score = base.metrics(logits,raw["target"])
                row.update({f"{name}_{key}":score[key] for key in ("bce","decisive_accuracy")})
            history.append(row)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"seed={config['seed']} epoch={epoch:03d} train={row['train_bce']:.6f} "
                  f"dev={row['dev_bce']:.6f} codes={used}/{config['num_prototypes']} resets={row['codes_reseeded']}",flush=True)
            if row["dev_bce"] < best:
                best = row["dev_bce"]
                checkpoint = dict(model_config=model.config,state_dict=model.state_dict(),epoch=epoch,
                    train_prior=saved["train_prior"],feature_names=manifest["feature_names"],preprocessing=preprocessing,
                    training=config,input_sha256=hashes,checkpoint_metric="dev_bce",optimizer_steps=steps,
                    parent_checkpoint_sha256=parent_hash)
                torch.save(checkpoint,output/"best.pt.tmp")
                (output/"best.pt.tmp").replace(output/"best.pt")
            if row["dev_bce"] < patience_best-config["min_delta"]:
                patience_best,stale = row["dev_bce"],0
            else:
                stale += 1
                if stale >= config["patience"]:
                    break
    checkpoint = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    metrics = dict(best_epoch=checkpoint["epoch"],last_epoch=history[-1]["epoch"],test_evaluated=False,
        elapsed_seconds=time.monotonic()-started,parent_checkpoint_sha256=parent_hash)
    for name,raw in (("train",train),("dev",dev)):
        logits = base.predict_logits(model,profiles,tensors[name],config["batch_size"])
        metrics[name] = dict(model=base.metrics(logits,raw["target"]),constant_baseline=base.metrics(
            np.full(len(raw["target"]),baseline_logit),raw["target"]))
    base.write_json(output/"metrics.json",metrics)
    if base.digest(parent_path) != parent_hash:
        raise ValueError("Baseline checkpoint changed")
    return metrics


def evaluate_test(data_dir,run_dir):
    directory,output = Path(data_dir).resolve(),Path(run_dir).resolve()
    record = base.read_json(output/"config.json")
    setup(record["training"])
    checkpoint_hash = base.digest(output/"best.pt")
    saved = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    values,manifest,state = base.load_profiles(directory)
    if (saved["input_sha256"] != base.provenance(directory) or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != state):
        raise ValueError("Frozen VQ checkpoint and test inputs differ")
    test = base.load_partition(directory,"test",len(values))
    model = QuantizedStintMLP(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    logits = base.predict_logits(model,torch.from_numpy(values),base.tensor_partition(test),record["training"]["batch_size"])
    baseline_logit = math.log(saved["train_prior"]/(1-saved["train_prior"]))
    result = dict(model=base.metrics(logits,test["target"]),constant_baseline=base.metrics(
        np.full(len(logits),baseline_logit),test["target"]),checkpoint_epoch=saved["epoch"])
    np.savez_compressed(output/"test_predictions.npz",logits=logits,target=test["target"],row_indices=test["row_indices"])
    metrics = base.read_json(output/"metrics.json") | dict(test_evaluated=True,test=result)
    base.write_json(output/"metrics.json",metrics)
    if base.digest(output/"best.pt") != checkpoint_hash:
        raise ValueError("Test evaluation modified the frozen VQ checkpoint")
    return result
