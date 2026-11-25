"""Learn lineup-conditioned pooling while keeping the 32 player types frozen."""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from .model import PooledQuantizedStintMLP


EXPERIMENT = Path(__file__).resolve().parent
DEFAULTS = dict(seed=42,epochs=100,batch_size=256,learning_rate=.001,patience=12,
    min_delta=.0001,threads=2,l2=.001,pooling="contextual",pool_hidden_dim=16)


def configuration(values=None):
    values = dict(values or {})
    if set(values)-set(DEFAULTS):
        raise ValueError("Unknown pooling training setting")
    config = DEFAULTS | values
    for name in ("seed","epochs","batch_size","patience","threads","pool_hidden_dim"):
        value = config[name]
        if isinstance(value,bool) or not isinstance(value,int) or value < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    for name in ("learning_rate","min_delta","l2"):
        value = config[name]
        if (isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid {name}")
    if config["learning_rate"] <= 0 or config["pooling"] not in {"mean","contextual"}:
        raise ValueError("Require a positive learning rate and mean/contextual pooling")
    return config


def setup(config):
    torch.set_num_threads(config["threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])


def state_hash(model,representation_only=False):
    """Hash complete parameters or just the frozen encoder/codebook tensors."""
    state = model.state_dict() if hasattr(model,"state_dict") else model
    digest = hashlib.sha256()
    included = 0
    for name,value in sorted(state.items()):
        if representation_only and not name.startswith(("encoder.","codebook.")):
            continue
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode()+b"\0"+str(array.shape).encode()+b"\0"+array.dtype.str.encode()+b"\0")
        digest.update(array.tobytes())
        included += 1
    if not included:
        raise ValueError("No model tensors were included in the hash")
    return digest.hexdigest()


@torch.no_grad()
def quantized_profiles(model,values):
    """Compute a frozen lookup table once, without fitting any profile or label."""
    model.eval()
    indices,vectors = model.encode_assignments(torch.as_tensor(values,dtype=next(model.parameters()).dtype))
    if (indices.shape != (len(values),) or vectors.shape != (len(values),32)
            or not bool(torch.isfinite(vectors).all()) or len(torch.unique(vectors,dim=0)) > 32):
        raise ValueError("Invalid fixed 32-type player representations")
    return indices.detach(),vectors.detach()


@torch.inference_mode()
def predict_quantized(model,profiles,partition,batch_size=256):
    model.eval()
    home = torch.as_tensor(partition["home_indices"],dtype=torch.long)
    away = torch.as_tensor(partition["away_indices"],dtype=torch.long)
    if not len(home) or home.shape != away.shape or home.shape[1:] != (5,):
        raise ValueError("Require nonempty aligned five-player lineups")
    output = []
    for start in range(0,len(home),batch_size):
        output.append(model.forward_quantized(profiles[home[start:start+batch_size]],
            profiles[away[start:start+batch_size]]).cpu().numpy())
    logits = np.concatenate(output)
    if logits.shape != (len(home),) or not np.isfinite(logits).all():
        raise ValueError("Invalid pooling-model predictions")
    return logits


@torch.inference_mode()
def attention_diagnostics(model,profiles,dev,batch_size=256):
    """Summarize dev attention weights without consulting outcome labels."""
    model.eval()
    all_weights,all_types = [],[]
    codebook = model.codebook.weight.detach()
    profile_types = (profiles[:,None,:]-codebook[None,:,:]).square().sum(-1).argmin(-1)
    for side in ("home_indices","away_indices"):
        indices = torch.as_tensor(dev[side],dtype=torch.long)
        for start in range(0,len(indices),batch_size):
            current = indices[start:start+batch_size]
            _,weights = model.pool_quantized(profiles[current])
            all_weights.append(weights.cpu().numpy())
            all_types.append(profile_types[current].cpu().numpy())
    weights,types = np.concatenate(all_weights).astype(np.float64),np.concatenate(all_types)
    probabilities = weights.astype(np.float64)
    probabilities /= probabilities.sum(axis=1,keepdims=True)
    entropy = -(probabilities*np.log(np.clip(probabilities,np.finfo(np.float64).tiny,1.))).sum(axis=1)
    mean_entropy = float(np.clip(entropy.mean(),0.,math.log(5)))
    means,stds,counts = [],[],[]
    for code in range(32):
        current = weights[types==code]
        counts.append(int(len(current)))
        means.append(float(current.mean()) if len(current) else None)
        stds.append(float(current.std()) if len(current) else None)
    return dict(pooling=model.config["pooling"],scope="dev only; no outcome labels",
        examples=len(dev["home_indices"]),lineups=len(weights),uniform_weight=.2,
        mean_entropy=mean_entropy,max_entropy=math.log(5),
        normalized_mean_entropy=mean_entropy/math.log(5),
        mean_max_weight=float(weights.max(axis=1).mean()),max_weight=float(weights.max()),
        mean_absolute_uniform_deviation=float(np.abs(weights-float(np.float32(.2))).mean()),
        fraction_lineups_nonuniform=float(np.any(np.abs(weights-.2)>1e-6,axis=1).mean()),
        per_type_weight_means=means,per_type_weight_std=stds,per_type_player_slots=counts)


def _assert_frozen(model,expected):
    if (state_hash(model,representation_only=True) != expected
            or any(parameter.requires_grad for parameter in model.encoder.parameters())
            or any(parameter.requires_grad for parameter in model.codebook.parameters())):
        raise ValueError("Frozen player encoder or codebook changed")


def run(data_dir,output_dir,parent_dir,config=None):
    config = configuration(config)
    directory,output,parent = [Path(path).resolve() for path in (data_dir,output_dir,parent_dir)]
    if any(output==path or output.is_relative_to(path) or path.is_relative_to(output) for path in (directory,parent)):
        raise ValueError("Keep pooling outputs separate from inputs and parent checkpoints")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh pooling fit directory")
    setup(config)
    parent_path = parent/"best.pt"
    parent_hash = base.digest(parent_path)
    saved = torch.load(parent_path,weights_only=True,map_location="cpu")
    values,manifest,preprocessing = base.load_profiles(directory)
    hashes = base.provenance(directory)
    if (saved["input_sha256"] != hashes or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != preprocessing or saved.get("checkpoint_metric") != "dev_bce"
            or saved["model_config"].get("num_prototypes") != 32
            or saved["model_config"].get("embedding_dim") != 32):
        raise ValueError("Frozen VQ32 initialization and pooling inputs differ")
    train,dev = [base.load_partition(directory,name,len(values)) for name in ("train","dev")]
    base.ensure_disjoint(train,dev)
    tensors = {"train":base.tensor_partition(train),"dev":base.tensor_partition(dev)}
    model_config = saved["model_config"] | dict(pooling=config["pooling"],pool_hidden_dim=config["pool_hidden_dim"])
    model = PooledQuantizedStintMLP(**model_config)
    missing,unexpected = model.load_state_dict(saved["state_dict"],strict=False)
    if set(missing) != {"pool_scorer.0.weight","pool_scorer.0.bias","pool_scorer.2.weight"} or unexpected:
        raise ValueError("Unexpected VQ32 warm-start mismatch")
    frozen_hash = state_hash(model,representation_only=True)
    if frozen_hash != state_hash(saved["state_dict"],representation_only=True):
        raise ValueError("Player representations differ from the frozen VQ32 parent")
    _,profiles = quantized_profiles(model,values)
    parameters = [(name,parameter) for name,parameter in model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam([
        {"params":[parameter for _,parameter in parameters if parameter.ndim>=2],"weight_decay":config["l2"]},
        {"params":[parameter for _,parameter in parameters if parameter.ndim<2],"weight_decay":0.}],
        lr=config["learning_rate"])
    record = dict(training=config,model_config=model_config,data_dir=str(directory),input_sha256=hashes,
        parent_checkpoint=str(parent_path),parent_checkpoint_sha256=parent_hash,parent_epoch=saved["epoch"],
        parent_selection="frozen VQ32 checkpoint selected by dev BCE",warm_start=True,
        initial_weight_sha256=state_hash(model),frozen_representation_sha256=frozen_hash,
        frozen_player_profiles=True,profile_count=32,profile_width=32,
        uses_fixed_player_statistics=True,uses_player_ids=False,context_features=[],duration_input=False,
        pooling_conditioning="own five-player lineup composition" if config["pooling"]=="contextual" else "none",
        team_identity_input=False,sample_unit="stint",checkpoint_metric="dev_bce",
        loss="equal-stint BCE only; no quantization auxiliary or codebook updates",
        optimizer="Adam; coupled L2 on trainable pool/scorer matrices, biases unpenalized",
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        trainable_count=sum(parameter.numel() for _,parameter in parameters),
        test_used_during_training=False,torch_version=str(torch.__version__))
    output.mkdir(parents=True,exist_ok=True)
    base.write_json(output/"config.json",record)
    generator = torch.Generator().manual_seed(config["seed"])
    best,patience_best,stale,steps = math.inf,math.inf,0,0
    started,history = time.monotonic(),[]
    with (output/"history.csv").open("w",newline="") as stream:
        writer = None
        for epoch in range(config["epochs"]+1):
            tick = time.monotonic()
            if epoch:
                model.train()
                order = torch.randperm(len(train["target"]),generator=generator)
                for batch in base.minibatches(order,config["batch_size"]):
                    optimizer.zero_grad(set_to_none=True)
                    home = profiles[tensors["train"]["home_indices"][batch]]
                    away = profiles[tensors["train"]["away_indices"][batch]]
                    logits = model.forward_quantized(home,away)
                    loss = F.binary_cross_entropy_with_logits(logits,tensors["train"]["target"][batch])
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite pooling-model training BCE")
                    loss.backward()
                    optimizer.step()
                    steps += 1
            _assert_frozen(model,frozen_hash)
            row = dict(epoch=epoch,optimizer_steps=steps)
            for name,raw in (("train",train),("dev",dev)):
                score = base.metrics(predict_quantized(model,profiles,tensors[name],config["batch_size"]),raw["target"])
                row.update({f"{name}_{key}":score[key] for key in ("bce","decisive_accuracy")})
            row["epoch_seconds"] = time.monotonic()-tick
            history.append(row)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"pooling={config['pooling']} seed={config['seed']} epoch={epoch:03d} "
                  f"train={row['train_bce']:.6f} dev={row['dev_bce']:.6f}",flush=True)
            if row["dev_bce"] < best:
                best = row["dev_bce"]
                checkpoint = dict(model_config=model.config,state_dict=model.state_dict(),epoch=epoch,
                    train_prior=saved["train_prior"],feature_names=manifest["feature_names"],preprocessing=preprocessing,
                    training=config,input_sha256=hashes,checkpoint_metric="dev_bce",optimizer_steps=steps,
                    parent_checkpoint_sha256=parent_hash,frozen_representation_sha256=frozen_hash)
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
    _assert_frozen(model,frozen_hash)
    baseline_logit = math.log(saved["train_prior"]/(1-saved["train_prior"]))
    measured = dict(best_epoch=checkpoint["epoch"],last_epoch=history[-1]["epoch"],test_evaluated=False,
        elapsed_seconds=time.monotonic()-started,parent_checkpoint_sha256=parent_hash,
        frozen_representation_sha256=frozen_hash)
    for name,raw in (("train",train),("dev",dev)):
        logits = predict_quantized(model,profiles,tensors[name],config["batch_size"])
        measured[name] = dict(model=base.metrics(logits,raw["target"]),constant_baseline=base.metrics(
            np.full(len(raw["target"]),baseline_logit),raw["target"]))
    base.write_json(output/"attention_diagnostics.json",attention_diagnostics(model,profiles,dev,config["batch_size"]))
    base.write_json(output/"metrics.json",measured)
    if base.digest(parent_path) != parent_hash:
        raise ValueError("Frozen VQ32 parent checkpoint changed")
    return measured


def evaluate_test(data_dir,run_dir):
    directory,output = Path(data_dir).resolve(),Path(run_dir).resolve()
    record = base.read_json(output/"config.json")
    setup(record["training"])
    before = base.digest(output/"best.pt")
    saved = torch.load(output/"best.pt",weights_only=True,map_location="cpu")
    values,manifest,preprocessing = base.load_profiles(directory)
    if (saved["input_sha256"] != base.provenance(directory) or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != preprocessing or record["data_dir"] != str(directory)):
        raise ValueError("Frozen pooling checkpoint and test data differ")
    model = PooledQuantizedStintMLP(**saved["model_config"])
    model.load_state_dict(saved["state_dict"],strict=True)
    _assert_frozen(model,record["frozen_representation_sha256"])
    _,profiles = quantized_profiles(model,values)
    test = base.load_partition(directory,"test",len(values))
    logits = predict_quantized(model,profiles,test,record["training"]["batch_size"])
    baseline_logit = math.log(saved["train_prior"]/(1-saved["train_prior"]))
    result = dict(model=base.metrics(logits,test["target"]),constant_baseline=base.metrics(
        np.full(len(logits),baseline_logit),test["target"]),checkpoint_epoch=saved["epoch"])
    np.savez_compressed(output/"test_predictions.npz",logits=logits,target=test["target"],row_indices=test["row_indices"])
    measured = base.read_json(output/"metrics.json") | dict(test_evaluated=True,test=result)
    base.write_json(output/"metrics.json",measured)
    _assert_frozen(model,record["frozen_representation_sha256"])
    if base.digest(output/"best.pt") != before:
        raise ValueError("Test inference modified the selected pooling checkpoint")
    return result
