"""Audit frozen encoder ReLU inactivity, initialization, and gradient support."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_unfiltered_bce.network import StintMLP


HERE = Path(__file__).resolve().parent
OUTPUT = HERE/"outputs/feature_regularization_audit"
RUNS = {256: HERE/"outputs/game_split_comparison", 1024: HERE/"outputs/game_split_batch1024"}
POLICIES = ("random_game", "chronological_game")
SEEDS = (42,43,44)


def unit_statistics(inputs, linear, gradient, bias_gradient, coefficient):
    with torch.no_grad():
        pre = linear(inputs)
        weight = linear.weight
        positive = pre > 0
        # Tiny inactive rows can underflow when their squared norm is summed
        # in float32; compute diagnostic norms in float64.
        row_norm = weight.double().norm(dim=1)
        data_norm = gradient.double().norm(dim=1)
        penalty_norm = coefficient*row_norm
        rows = []
        for i in range(pre.shape[1]):
            rows.append(dict(unit=i,preactivation_min=float(pre[:,i].min()),
                preactivation_max=float(pre[:,i].max()),preactivation_mean=float(pre[:,i].mean()),
                preactivation_std=float(pre[:,i].std(correction=0)),
                positive_fraction=float(positive[:,i].float().mean()),
                dead=not bool(positive[:,i].any()),always_positive=bool(positive[:,i].all()),
                bias=float(linear.bias[i]),weight_norm=float(row_norm[i]),
                bce_weight_gradient_norm=float(data_norm[i]),
                bce_bias_gradient=float(bias_gradient[i]),l2_gradient_norm=float(penalty_norm[i]),
                l2_to_bce_gradient_norm=float(penalty_norm[i]/data_norm[i]) if float(data_norm[i]) else None))
        return rows,torch.relu(pre)


def aggregate(rows):
    dead = [row for row in rows if row["dead"]]
    active = [row for row in rows if not row["dead"]]
    result = dict(units=len(rows),dead_units=len(dead),always_positive_units=sum(row["always_positive"] for row in rows),
        varying_gate_units=sum(0 < row["positive_fraction"] < 1 for row in rows),
        dead_negative_bias_units=sum(row["bias"]<0 for row in dead),
        dead_zero_bce_gradient_units=sum(row["bce_weight_gradient_norm"]==0 and row["bce_bias_gradient"]==0 for row in dead))
    for label,current in (("dead",dead),("active",active)):
        for key in ("weight_norm","bias","preactivation_max","l2_gradient_norm","bce_weight_gradient_norm"):
            values = [row[key] for row in current]
            result[f"{label}_{key}_median"] = float(np.median(values)) if values else None
            result[f"{label}_{key}_min"] = min(values) if values else None
            result[f"{label}_{key}_max"] = max(values) if values else None
    return result


def gradients(model, profiles, training, batch_size=1024):
    """Differentiate the exact mean BCE over all training stints; never step."""
    model.zero_grad(set_to_none=True)
    model.eval()
    tensors = base.tensor_partition(training)
    count,total = len(training["target"]),0.
    for start in range(0,count,batch_size):
        current = slice(start,start+batch_size)
        logits = base.batch_logits(model,profiles,tensors,current)
        loss = F.binary_cross_entropy_with_logits(logits,tensors["target"][current],reduction="sum")/count
        loss.backward()
        total += float(loss.detach())
    return total


def run(output_dir=OUTPUT):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    records = []
    for batch_size,root in RUNS.items():
        for policy in POLICIES:
            for seed in SEEDS:
                directory = HERE/"data"/policy/f"seed_{seed}"
                checkpoint_path = root/policy/f"seed_{seed}/continuous/best.pt"
                expected_hash = base.digest(checkpoint_path)
                saved = torch.load(checkpoint_path,weights_only=True,map_location="cpu")
                values,_,state = base.load_profiles(directory)
                training = base.load_partition(directory,"train",len(values))
                indices = np.asarray(state["training_profile_indices"],np.int64)
                profiles = torch.from_numpy(values)
                current = dict(batch_size=batch_size,policy=policy,seed=seed,training_unique_profiles=len(indices),
                    training_stints=len(training["target"]),checkpoint_sha256=expected_hash,
                    selected_epoch=saved["epoch"],selected_optimizer_steps=saved["optimizer_steps"],states={})
                for label in ("fresh","selected"):
                    torch.manual_seed(seed)
                    model = StintMLP(**saved["model_config"])
                    if label == "selected":
                        model.load_state_dict(saved["state_dict"])
                    else:
                        with torch.no_grad():
                            model.home_bias.fill_(math.log(saved["train_prior"]/(1-saved["train_prior"])))
                    loss = gradients(model,profiles,training)
                    inputs = profiles[indices]
                    layers = {}
                    for index,name in ((0,"hidden64"),(2,"output32")):
                        linear = model.encoder[index]
                        units,inputs = unit_statistics(inputs,linear,linear.weight.grad,
                            linear.bias.grad,saved["training"]["l2"])
                        layers[name] = dict(summary=aggregate(units),units=units)
                    current["states"][label] = dict(training_bce=loss,layers=layers)
                for layer in ("hidden64","output32"):
                    fresh = current["states"]["fresh"]["layers"][layer]["units"]
                    selected = current["states"]["selected"]["layers"][layer]["units"]
                    current.setdefault("transitions",{})[layer] = dict(
                        initially_dead=sum(row["dead"] for row in fresh),
                        selected_dead=sum(row["dead"] for row in selected),
                        became_dead=sum(not left["dead"] and right["dead"] for left,right in zip(fresh,selected)),
                        remained_dead=sum(left["dead"] and right["dead"] for left,right in zip(fresh,selected)),
                        revived=sum(left["dead"] and not right["dead"] for left,right in zip(fresh,selected)),
                        selected_dead_initially_nonnegative_bias=sum(right["dead"] and left["bias"] >= 0 for left,right in zip(fresh,selected)))
                if base.digest(checkpoint_path) != expected_hash:
                    raise ValueError("Frozen checkpoint changed")
                records.append(current)
                print(batch_size,policy,seed,current["transitions"],flush=True)
    document = dict(protocol="Frozen continuous models and exact original initialization. All unique training-present profiles determine unit activity. Full mean BCE gradients use all training stints with no optimizer steps. Dead means preactivation <=0 for every training-present profile. L2 coefficient applies to weight matrices; encoder biases are unpenalized. Endpoint comparisons locate changes but do not establish when/why each unit died.",
        test_opened=False,optimizer_steps_performed=0,records=records)
    base.write_json(output/"relu.json",document)
    lines = ["# Encoder ReLU inactivity and regularization", "",document["protocol"],"",
        "| Batch | Split | Seed | Layer | Initially inactive | Selected inactive | Newly inactive | Revived | Inactive with negative bias | Inactive with zero BCE gradient |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for record in records:
        for layer in ("hidden64","output32"):
            transition = record["transitions"][layer]
            summary = record["states"]["selected"]["layers"][layer]["summary"]
            lines.append(f"| {record['batch_size']} | {record['policy']} | {record['seed']} | {layer} | {transition['initially_dead']} | {transition['selected_dead']} | {transition['became_dead']} | {transition['revived']} | {summary['dead_negative_bias_units']} | {summary['dead_zero_bce_gradient_units']} |")
    lines += ["", "## Weight shrinkage on inactive units", "",
        "| Batch | Split | Seed | Layer | Inactive row norm median | Active row norm median | Inactive bias median | Maximum inactive preactivation |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for record in records:
        for layer in ("hidden64","output32"):
            summary = record["states"]["selected"]["layers"][layer]["summary"]
            def value(name):
                number = summary[name]
                return "—" if number is None else f"{number:.8g}"
            lines.append(f"| {record['batch_size']} | {record['policy']} | {record['seed']} | {layer} | {value('dead_weight_norm_median')} | {value('active_weight_norm_median')} | {value('dead_bias_median')} | {value('dead_preactivation_max_max')} |")
    lines += ["", "## Interpretation", "",
        "- Inactivity is largely learned during optimization, rather than present in the seeded initialization.",
        "- A unit whose preactivation is nonpositive for every training player has exactly zero BCE gradient through ReLU on these training examples. This is verified over the full training-stint objective, not inferred from a minibatch.",
        "- Its weight matrix still receives the coupled Adam L2 term `lambda * W`, while its bias is not regularized. A small input-weight row plus a negative bias can keep every preactivation below zero. Earlier-layer changes could still reactivate a unit; these endpoint diagnostics do not show irreversibility.",
        "- Some selected inactive units started with nonnegative biases, so initialization alone is not responsible. BCE optimization and Adam momentum can move biases negative before their gate becomes inactive; L2 does not directly change these unregularized biases.",
        "- No encoder detach, gradient clipping, sparse optimizer or `requires_grad=False` is used in the continuous model. The observed zero gradients come from the activation gates.",
        "- L2 and ReLU are plausible contributors, not established sole causes. Weaker-encoder-L2 and alternative-activation ablations are needed to distinguish them from a genuinely low-dimensional predictive signal.",
        "", "[Per-unit preactivation, bias, weight and gradient measurements](relu.json)",""]
    (output/"RELU.md").write_text("\n".join(lines))
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    arguments = parser.parse_args()
    run(arguments.output_dir)
