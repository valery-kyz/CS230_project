"""Learn direct type-interaction/team tables over the frozen VQ32 dictionary."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_vq_pooling.train import setup,state_hash
from . import data
from .model import TeamTypePoolingMLP


EXPERIMENT = Path(__file__).resolve().parent
MODES = ("mean","composition","team_composition")
DEFAULTS = dict(seed=42,epochs=100,batch_size=256,learning_rate=.001,patience=12,
    min_delta=.0001,threads=2,head_l2=.001,pool_l2=0.,pooling="team_composition")


def configuration(values=None):
    values = dict(values or {})
    if set(values)-set(DEFAULTS):
        raise ValueError("Unknown team-pooling setting")
    result = DEFAULTS | values
    for key in ("seed","epochs","batch_size","patience","threads"):
        if isinstance(result[key],bool) or not isinstance(result[key],int) or result[key] < (0 if key=="seed" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate","min_delta","head_l2","pool_l2"):
        if (isinstance(result[key],bool) or not isinstance(result[key],(int,float))
                or not math.isfinite(result[key]) or result[key]<0):
            raise ValueError(f"Invalid {key}")
    if result["learning_rate"]<=0 or result["pooling"] not in MODES:
        raise ValueError("Require valid learning rate and pooling mode")
    return result


@torch.no_grad()
def profile_types(model,profiles):
    model.eval()
    ids,_ = model.encode_assignments(torch.as_tensor(profiles))
    return ids.detach().clone()


def batch_logits(model,types,partition,indices):
    return model.forward_types(types[partition["home_indices"][indices]],types[partition["away_indices"][indices]],
        torch.as_tensor(partition["home_team_ids"][indices]),torch.as_tensor(partition["away_team_ids"][indices]))


@torch.no_grad()
def predict(model,types,partition,batch_size):
    model.eval()
    values = [batch_logits(model,types,partition,np.arange(start,min(start+batch_size,len(partition["target"]))))
              .cpu().numpy() for start in range(0,len(partition["target"]),batch_size)]
    logits = np.concatenate(values)
    if logits.shape != partition["target"].shape or not np.isfinite(logits).all():
        raise ValueError("Invalid team-pooling logits")
    return logits


@torch.no_grad()
def diagnostics(model,types,partition,batch_size):
    model.eval()
    weights,teams,player_types = [],[],[]
    for side in ("home","away"):
        for start in range(0,len(partition["target"]),batch_size):
            current = types[partition[f"{side}_indices"][start:start+batch_size]]
            team = torch.as_tensor(partition[f"{side}_team_ids"][start:start+batch_size])
            _,attention = model.pool_types(current,team)
            weights.append(attention.cpu().numpy())
            player_types.append(current.cpu().numpy())
            teams.append(np.repeat(team.cpu().numpy()[:,None],5,axis=1))
    weights,teams,player_types = np.concatenate(weights).astype(np.float64),np.concatenate(teams),np.concatenate(player_types)
    probabilities = weights/weights.sum(axis=1,keepdims=True)
    entropy = -(probabilities*np.log(np.clip(probabilities,np.finfo(np.float64).tiny,1))).sum(axis=1)
    count = model.config["num_teams"]
    means,counts = np.full((count,32),np.nan),np.zeros((count,32),np.int64)
    for team in range(count):
        for code in range(32):
            values = weights[(teams==team)&(player_types==code)]
            counts[team,code] = len(values)
            if len(values):
                means[team,code] = values.mean()
    return dict(pooling=model.config["pooling"],scope="dev only",examples=len(partition["target"]),lineups=len(weights),
        mean_entropy=float(entropy.mean()),mean_max_weight=float(weights.max(axis=1).mean()),max_weight=float(weights.max()),
        mean_absolute_uniform_deviation=float(np.abs(weights-float(np.float32(.2))).mean()),
        fraction_nonuniform=float(np.any(np.abs(weights-.2)>1e-6,axis=1).mean()),
        type_interaction_norm=float(model.type_interactions.norm()),team_bias_norm=float(model.team_type_bias.weight[1:].norm()),
        team_type_mean_weights=[[None if not np.isfinite(value) else float(value) for value in row] for row in means],
        team_type_player_slots=counts.tolist())


def assert_frozen(model,expected):
    if state_hash(model,representation_only=True)!=expected or any(
            parameter.requires_grad for module in (model.encoder,model.codebook) for parameter in module.parameters()):
        raise ValueError("Frozen VQ32 player representations changed")


def run(data_dir,output_dir,parent_dir,config=None):
    config = configuration(config)
    directory,output,parent = [Path(path).resolve() for path in (data_dir,output_dir,parent_dir)]
    if any(output==path or output.is_relative_to(path) or path.is_relative_to(output) for path in (directory,parent)):
        raise ValueError("Keep team-pooling outputs separate from input sources")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh fit directory")
    setup(config)
    cache = data.load_cache(directory)
    parent_hash = base.digest(parent/"best.pt")
    saved = torch.load(parent/"best.pt",weights_only=True,map_location="cpu")
    if (saved["input_sha256"]!=cache["hashes"] or saved["feature_names"]!=cache["manifest"]["feature_names"]
            or saved["preprocessing"]!=cache["preprocessing"] or saved["model_config"]["num_prototypes"]!=32
            or saved["model_config"]["embedding_dim"]!=32):
        raise ValueError("Frozen VQ32 parent and team-pooling data differ")
    model_config = saved["model_config"] | dict(num_teams=len(cache["team_vocabulary"])+1,pooling=config["pooling"])
    model = TeamTypePoolingMLP(**model_config)
    missing,unexpected = model.load_state_dict(saved["state_dict"],strict=False)
    if set(missing)!={"type_interactions","team_type_bias.weight"} or unexpected:
        raise ValueError("Unexpected VQ32 parent initialization mismatch")
    representation_hash = state_hash(model,representation_only=True)
    if representation_hash != state_hash(saved["state_dict"],representation_only=True):
        raise ValueError("VQ32 parent representations changed during initialization")
    types = profile_types(model,cache["profiles"])
    head = [(name,p) for name,p in model.named_parameters() if p.requires_grad and name.startswith(("scorer.","home_bias"))]
    pool = [model.type_interactions,model.team_type_bias.weight]
    optimizer = torch.optim.Adam([
        {"params":[p for _,p in head if p.ndim>=2],"weight_decay":config["head_l2"]},
        {"params":[p for _,p in head if p.ndim<2],"weight_decay":0.},
        {"params":pool,"weight_decay":config["pool_l2"]}],lr=config["learning_rate"])
    record = dict(training=config,model_config=model_config,data_dir=str(directory),input_sha256=cache["hashes"],
        team_identity_sha256=cache["team_identity_sha256"],parent_checkpoint=str(parent/"best.pt"),parent_checkpoint_sha256=parent_hash,
        initial_weight_sha256=state_hash(model),frozen_representation_sha256=representation_hash,
        frozen_player_profiles=True,profile_count=32,profile_width=32,team_count=len(cache["team_vocabulary"]),
        uses_fixed_player_statistics=True,uses_player_ids=False,team_identity_input=config["pooling"]=="team_composition",
        sample_unit="stint",checkpoint_metric="dev_bce",test_used_during_training=False,
        parameter_count=sum(p.numel() for p in model.parameters()),
        loss="equal-stint BCE; separate head and pooling L2; fixed player encoder/codebook")
    output.mkdir(parents=True,exist_ok=True)
    base.write_json(output/"config.json",record)
    base.write_json(output/"team_vocabulary.json",cache["team_vocabulary"])
    partitions = cache["partitions"]
    generator = torch.Generator().manual_seed(config["seed"])
    best,patience_best,stale,steps = math.inf,math.inf,0,0
    started,history = time.monotonic(),[]
    with (output/"history.csv").open("w",newline="") as stream:
        writer = None
        for epoch in range(config["epochs"]+1):
            if epoch:
                model.train()
                order = torch.randperm(len(partitions["train"]["target"]),generator=generator)
                for batch in base.minibatches(order,config["batch_size"]):
                    indices = batch.numpy()
                    optimizer.zero_grad(set_to_none=True)
                    logits = batch_logits(model,types,partitions["train"],indices)
                    loss = F.binary_cross_entropy_with_logits(logits,torch.from_numpy(partitions["train"]["target"][indices]))
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite team-pooling training loss")
                    loss.backward()
                    optimizer.step()
                    steps += 1
            assert_frozen(model,representation_hash)
            row = dict(epoch=epoch,optimizer_steps=steps,type_interaction_norm=float(model.type_interactions.detach().norm()),
                       team_bias_norm=float(model.team_type_bias.weight[1:].detach().norm()))
            for name in ("train","dev"):
                partition = partitions[name]
                score = base.metrics(predict(model,types,partition,config["batch_size"]),partition["target"])
                row.update({f"{name}_{key}":score[key] for key in ("bce","decisive_accuracy")})
            history.append(row)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"pooling={config['pooling']} seed={config['seed']} epoch={epoch:03d} "
                f"train={row['train_bce']:.6f} dev={row['dev_bce']:.6f} A={row['type_interaction_norm']:.4g} B={row['team_bias_norm']:.4g}",flush=True)
            if row["dev_bce"]<best:
                best = row["dev_bce"]
                checkpoint = dict(model_config=model.config,state_dict=model.state_dict(),epoch=epoch,
                    train_prior=saved["train_prior"],feature_names=cache["manifest"]["feature_names"],preprocessing=cache["preprocessing"],
                    training=config,input_sha256=cache["hashes"],checkpoint_metric="dev_bce",
                    team_identity_sha256=cache["team_identity_sha256"],team_vocabulary=cache["team_vocabulary"],
                    frozen_representation_sha256=representation_hash,parent_checkpoint_sha256=parent_hash)
                torch.save(checkpoint,output/"best.pt.tmp")
                (output/"best.pt.tmp").replace(output/"best.pt")
            if row["dev_bce"]<patience_best-config["min_delta"]:
                patience_best,stale = row["dev_bce"],0
            else:
                stale += 1
                if stale>=config["patience"]:
                    break
    checkpoint = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    assert_frozen(model,representation_hash)
    result = dict(best_epoch=checkpoint["epoch"],last_epoch=history[-1]["epoch"],test_evaluated=False,
                  elapsed_seconds=time.monotonic()-started)
    prior_logit = math.log(saved["train_prior"]/(1-saved["train_prior"]))
    for name in ("train","dev"):
        partition = partitions[name]
        result[name] = dict(model=base.metrics(predict(model,types,partition,config["batch_size"]),partition["target"]),
            constant_baseline=base.metrics(np.full(len(partition["target"]),prior_logit),partition["target"]))
    base.write_json(output/"attention_diagnostics.json",diagnostics(model,types,partitions["dev"],config["batch_size"]))
    np.save(output/"type_interactions.npy",model.type_interactions.detach().numpy(),allow_pickle=False)
    np.save(output/"team_type_bias.npy",model.team_type_bias.weight.detach().numpy(),allow_pickle=False)
    base.write_json(output/"metrics.json",result)
    if base.digest(parent/"best.pt")!=parent_hash:
        raise ValueError("Frozen VQ32 parent changed")
    return result


def evaluate_test(data_dir,run_dir):
    output = Path(run_dir).resolve()
    record = base.read_json(output/"config.json")
    setup(record["training"])
    before = base.digest(output/"best.pt")
    cache = data.load_cache(data_dir,training=False)
    saved = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    if (record["input_sha256"]!=cache["hashes"] or record["team_identity_sha256"]!=cache["team_identity_sha256"]
            or saved["team_vocabulary"]!=cache["team_vocabulary"] or record["data_dir"]!=str(cache["directory"])):
        raise ValueError("Frozen team-pooling data or team identities changed")
    model = TeamTypePoolingMLP(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    assert_frozen(model,record["frozen_representation_sha256"])
    types = profile_types(model,cache["profiles"])
    test = cache["partitions"]["test"]
    logits = predict(model,types,test,record["training"]["batch_size"])
    result = dict(model=base.metrics(logits,test["target"]))
    np.savez_compressed(output/"test_predictions.npz",logits=logits,target=test["target"],row_indices=test["row_indices"])
    base.write_json(output/"metrics.json",base.read_json(output/"metrics.json") | dict(test_evaluated=True,test=result))
    if base.digest(output/"best.pt")!=before:
        raise ValueError("Test inference changed the frozen checkpoint")
    return result
