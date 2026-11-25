"""Train/dev-only encoder L2 ablation; retain the original head and data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_unfiltered_bce.network import StintMLP


HERE = Path(__file__).resolve().parent
DATA = HERE/"data/chronological_game"
OUTPUT = HERE/"outputs/feature_regularization_audit/encoder_l2"
VARIANTS = {"original":.001,"weaker":.0001,"none":0.}
SEEDS = (42,43,44)
CONFIG = dict(batch_size=1024,learning_rate=.001,epochs=100,patience=12,min_delta=.0001,
              head_l2=.001,threads=2)


def state_hash(model):
    digest = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def parameter_groups(model,encoder_l2,head_l2):
    """Preserve zero bias regularization and change only encoder matrix L2."""
    return [dict(params=[p for name,p in model.named_parameters() if name.startswith("encoder.") and p.ndim>=2],weight_decay=encoder_l2),
            dict(params=[p for name,p in model.named_parameters() if not name.startswith("encoder.") and p.ndim>=2],weight_decay=head_l2),
            dict(params=[p for p in model.parameters() if p.ndim<2],weight_decay=0.)]


@torch.no_grad()
def geometry(model,profiles):
    hidden = model.encoder[:2](profiles)
    states = model.encoder[2:](hidden)
    result = {}
    for label,values in (("hidden",hidden),("output",states)):
        centered = values.to(torch.float64)-values.to(torch.float64).mean(0)
        eigenvalues = torch.linalg.svdvals(centered).square()
        probabilities = eigenvalues/eigenvalues.sum()
        positive = probabilities[probabilities>0]
        result[f"{label}_dead_units"] = int((values==0).all(0).sum())
        result[f"{label}_first_pc"] = float(probabilities[0])
        result[f"{label}_effective_rank"] = float(torch.exp(-(positive*positive.log()).sum()))
    return result


def fit(root,variant,seed,config=CONFIG):
    output = Path(root)/variant/f"seed_{seed}"
    if output.exists():
        raise ValueError("Preserve existing probe fits; choose a fresh output directory")
    directory = DATA/f"seed_{seed}"
    values,manifest,preprocessing = base.load_profiles(directory)
    train = base.load_partition(directory,"train",len(values))
    dev = base.load_partition(directory,"dev",len(values))
    base.ensure_disjoint(train,dev)
    profiles = torch.from_numpy(values)
    tensors = {"train":base.tensor_partition(train),"dev":base.tensor_partition(dev)}
    training_profiles = profiles[preprocessing["training_profile_indices"]]
    torch.set_num_threads(config["threads"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StintMLP(feature_count=507,dropout=0.,encoder_hidden_dim=64,embedding_dim=32,head_hidden_dims=(64,32))
    prior = float(train["target"].mean())
    with torch.no_grad():model.home_bias.fill_(math.log(prior/(1-prior)))
    optimizer = torch.optim.Adam(parameter_groups(model,VARIANTS[variant],config["head_l2"]),lr=config["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    record = dict(training=config|dict(seed=seed,encoder_l2=VARIANTS[variant]),model_config=model.config,
        input_sha256=base.provenance(directory),initial_state_sha256=state_hash(model),
        feature_names=manifest["feature_names"],data_dir=str(directory),
        selection="lowest dev BCE; epoch zero eligible",test_opened=False,
        code_sha256={str(path):base.digest(path) for path in (Path(__file__),Path(base.__file__),base.ROOT/"network.py")})
    output.mkdir(parents=True)
    base.write_json(output/"config.json",record)
    best,patience_best,stale,steps = math.inf,math.inf,0,0
    started = time.monotonic()
    history = []
    with (output/"history.csv").open("w",newline="") as stream:
        writer = None
        for epoch in range(config["epochs"]+1):
            if epoch:
                model.train()
                order = torch.randperm(len(train["target"]),generator=generator)
                for indices in base.minibatches(order,config["batch_size"]):
                    optimizer.zero_grad(set_to_none=True)
                    logits = base.batch_logits(model,profiles,tensors["train"],indices)
                    loss = F.binary_cross_entropy_with_logits(logits,tensors["train"]["target"][indices])
                    if not torch.isfinite(loss):raise ValueError("Nonfinite probe BCE")
                    loss.backward()
                    optimizer.step()
                    steps += 1
            model.eval()
            row = dict(epoch=epoch,optimizer_steps=steps)
            for name,partition in (("train",train),("dev",dev)):
                logits = base.predict_logits(model,profiles,tensors[name],config["batch_size"])
                measured = base.metrics(logits,partition["target"])
                row[f"{name}_bce"] = measured["bce"]
                row[f"{name}_decisive_accuracy"] = measured["decisive_accuracy"]
            row.update(geometry(model,training_profiles))
            history.append(row)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"{variant} seed={seed} epoch={epoch} dev={row['dev_bce']:.6f} "
                  f"dead={row['output_dead_units']} rank={row['output_effective_rank']:.3f}",flush=True)
            if row["dev_bce"]<best:
                best = row["dev_bce"]
                torch.save(dict(state_dict=model.state_dict(),model_config=model.config,epoch=epoch,
                    input_sha256=record["input_sha256"],training=record["training"]),output/"best.pt")
                selected = row.copy()
            if epoch==0 or row["dev_bce"]<patience_best-config["min_delta"]:
                patience_best,stale = row["dev_bce"],0
            else:
                stale += 1
                if stale>=config["patience"]:break
    result = dict(best_epoch=selected["epoch"],last_epoch=history[-1]["epoch"],selected=selected,
                  initial=history[0],final=history[-1],test_opened=False,elapsed_seconds=time.monotonic()-started)
    if variant=="original":
        reference = base.read_json(HERE/f"outputs/game_split_batch1024/chronological_game/seed_{seed}/continuous/metrics.json")
        if (reference["best_epoch"]!=result["best_epoch"] or reference["last_epoch"]!=result["last_epoch"]
                or abs(reference["dev"]["model"]["bce"]-selected["dev_bce"])>1e-12):
            raise ValueError("Probe control did not reproduce the original batch1024 model")
        result["original_control_reproduced"] = True
    base.write_json(output/"metrics.json",result)
    return result


def summarize(root=OUTPUT):
    root = Path(root)
    groups,files = [],{}
    for variant in VARIANTS:
        fits = [base.read_json(root/variant/f"seed_{seed}/metrics.json") for seed in SEEDS]
        group = dict(variant=variant,encoder_l2=VARIANTS[variant],head_l2=.001,
            selected_epochs=[fit["best_epoch"] for fit in fits])
        for key in ("train_bce","dev_bce","dev_decisive_accuracy","hidden_dead_units","output_dead_units",
                    "hidden_first_pc","output_first_pc","hidden_effective_rank","output_effective_rank"):
            group[key] = float(np.mean([fit["selected"][key] for fit in fits]))
        groups.append(group)
        for seed in SEEDS:
            for name in ("config.json","best.pt","metrics.json","history.csv"):
                path = root/variant/f"seed_{seed}"/name
                files[str(path.resolve())] = base.digest(path)
    result = dict(protocol="Chronological continuous MLP only; batch1024; same initialization/data per seed; encoder L2 alone varies; no test evaluation.",
                  groups=groups,files_sha256=files,test_opened=False)
    base.write_json(root/"summary.json",result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--worker",choices=list(VARIANTS))
    args = parser.parse_args()
    if args.worker:
        for seed in SEEDS:fit(args.output_dir,args.worker,seed)
    else:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        children = []
        try:
            for variant in VARIANTS:
                log = (args.output_dir/f"{variant}.log").open("w")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.stints_game_split_vq32.regularization_probe",
                    "--output-dir",str(args.output_dir.resolve()),"--worker",variant],stdout=log,stderr=subprocess.STDOUT,cwd=HERE.parents[1])
                children.append((process,log))
            while any(process.poll() is None for process,_ in children):
                if any(process.poll() not in (0,None) for process,_ in children):raise RuntimeError("Probe worker failed; inspect logs")
                time.sleep(1)
            if any(process.returncode for process,_ in children):raise RuntimeError("Probe worker failed")
        finally:
            for process,log in children:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
        print(summarize(args.output_dir))


if __name__ == "__main__":main()
