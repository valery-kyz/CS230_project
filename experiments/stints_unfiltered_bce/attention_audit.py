"""Audit attention/PMA artifacts, opening test only after the experiment finishes."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from .attention import EXPECTED_PARAMETERS, training_config
from .attention_network import StintAttention
from .audit import near, optimizer_excludes_biases, require
from .memorization import measure, select_examples
from .train import (ROOT, digest, load_partition, load_profiles, metrics, predict_logits,
                    provenance, read_json, tensor_partition, write_json)


def restore(checkpoint, variant):
    model = StintAttention(**checkpoint["model_config"]).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    require(model.config["pooling"] == variant, "Checkpoint pooling differs")
    require(sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS[variant], "Wrong parameter count")
    require(model.scorer[0].in_features == (512 if variant == "pma" else 128), "Wrong pooled head width")
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), "Nonfinite model parameter")
    require(all(m.p == 0. for m in model.modules() if isinstance(m, torch.nn.Dropout)), "Dropout is enabled")
    if variant == "pma":
        require(tuple(model.pma.queries.shape) == (4, 32), "PMA must retain four 32-dimensional queries")
    return model


def check_l2(model, coefficient):
    # The imported source-policy check verifies the actual trainer construction.
    groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": coefficient},
              {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.}]
    optimizer = torch.optim.Adam(groups, lr=.001)
    decay = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    require(all(decay[id(p)] == (coefficient if p.ndim >= 2 else 0.)
                for p in model.parameters()), "Matrix/bias/LayerNorm L2 policy differs")
    if model.pma is not None:
        require(decay[id(model.pma.queries)] == coefficient, "PMA query matrix is missing L2")


def capacity_audit(data_dir, output, settings):
    capacity = output / "memorization"
    recorded, selection = read_json(capacity / "summary.json"), read_json(capacity / "selection.json")
    require(recorded["passed"] is True and selection["source_partition"] == "train"
            and not selection["dev_used"] and not selection["test_used"], "Capacity checks used held-out data")
    directory = data_dir / f"seed_{settings['memorization']['data_seed']}"
    files = {"profiles.npy", "train.npz", "preprocessing.json", "feature_manifest.json"}
    require(set(selection["input_sha256"]) == files, "Capacity provenance includes held-out files")
    require(all(digest(directory / name) == selection["input_sha256"][name] for name in files),
            "Capacity inputs changed")
    profiles, _, _ = load_profiles(directory)
    train = load_partition(directory, "train", len(profiles))
    expected, _ = select_examples(profiles, train, settings["memorization"]["sample_size"],
                                  settings["memorization"]["sample_seed"])
    with np.load(capacity / "sample.npz", allow_pickle=False) as sample:
        for key, value in expected.items():
            np.testing.assert_array_equal(sample[key], value)
    require(selection["source_row_indices"] == expected["row_indices"].tolist(), "Capacity row identities differ")
    pairs = {(v, seed) for v in settings["variants"] for seed in settings["seeds"]}
    require({(r["variant"], r["seed"]) for r in recorded["results"]} == pairs
            and len(recorded["results"]) == len(pairs), "Missing or repeated capacity runs")
    home = torch.from_numpy(profiles[expected["home_indices"]])
    away = torch.from_numpy(profiles[expected["away_indices"]])
    for entry in recorded["results"]:
        path = capacity / entry["variant"] / f"seed_{entry['seed']}"
        measured = read_json(path / "metrics.json")
        require(entry["metrics"] == measured and not measured["dev_used"] and not measured["test_used"],
                "Capacity metrics/partition isolation differ")
        saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        require(saved["settings"]["l2"] == saved["settings"]["dropout"] == 0., "Capacity regularization is enabled")
        require(saved["seed"] == measured["seed"] == entry["seed"] and
                saved["selected_update"] == measured["selected_update"], "Capacity checkpoint seed/update differs")
        model = restore(saved, entry["variant"])
        with np.load(path / "predictions.npz", allow_pickle=False) as pred, torch.no_grad():
            np.testing.assert_array_equal(pred["target"], expected["target"])
            np.testing.assert_allclose(pred["logit"], model(home, away).numpy(), rtol=1e-5, atol=1e-5)
            require(measure(pred["logit"], pred["target"], saved["settings"]) == measured["final"]
                    and measured["final"]["passed"], "Capacity pass cannot be reproduced")
        require(all(error <= 1e-5 for error in entry["invariance"].values()), "Capacity invariance check failed")
    return len(pairs)


def audit_run(path, expected, hashes):
    metadata, result = read_json(path / "config.json"), read_json(path / "metrics.json")
    saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    variant = expected["model_config"]["pooling"]
    require(metadata["training"] == saved["training"] == expected, f"Training settings differ: {path}")
    require(metadata["input_sha256"] == saved["input_sha256"] == hashes and "test.npz" not in hashes,
            f"Training provenance differs or includes test: {path}")
    require(metadata["context_features"] == [] and not metadata["test_used_during_training"]
            and not result["test_evaluated"], f"Context/test used during training: {path}")
    model = restore(saved, variant)
    require(metadata["parameter_count"] == EXPECTED_PARAMETERS[variant], "Wrong run parameter metadata")
    check_l2(model, expected["l2"])
    with (path / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    require([int(r["epoch"]) for r in history] == list(range(len(history))), "Noncontiguous history")
    values = [float(row["dev_bce"]) for row in history]
    require(values and all(math.isfinite(value) for value in values), "Invalid history BCE")
    best = min(range(len(values)), key=values.__getitem__)
    require(saved["epoch"] == result["best_epoch"] == best, "Checkpoint is not the lowest-dev-BCE epoch")
    require(result["last_epoch"] == len(history)-1, "Last epoch mismatch")
    for split in ("train", "dev"):
        near(result[split]["model"]["bce"], float(history[best][f"{split}_bce"]), "Checkpoint/history BCE differ")
        score = result[split]["model"]
        require(score["examples"] == score["wins"]+score["ties"]+score["losses"]
                and score["decisive_examples"] == score["wins"]+score["losses"], "Outcome/accuracy counts differ")
    previous, stale, stopping = math.inf, 0, None
    for epoch, value in enumerate(values):
        if epoch == 0 or value < previous-expected["min_delta"]:
            previous, stale = value, 0
        else:
            stale += 1
            if stale >= expected["patience"]:
                stopping = epoch
                break
    require(result["last_epoch"] == (expected["epochs"] if stopping is None else stopping), "Early stopping differs")
    return dict(variant=variant, seed=expected["seed"], **result)


def check_comparison(row, scores):
    for split in ("train", "dev", "test"):
        for metric in ("bce", "decisive_accuracy"):
            values = [score[split][metric] for score in scores]
            if any(value is None for value in values):
                require(row[f"{split}_{metric}_mean"] is None, "Missing accuracy incorrectly aggregated")
            else:
                near(row[f"{split}_{metric}_mean"], statistics.mean(values), "Comparison mean differs")
                near(row[f"{split}_{metric}_std"], statistics.stdev(values) if len(values)>1 else 0.,
                     "Comparison standard deviation differs")


def check_csv(path, expected):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(expected), f"CSV row count differs: {path}")
    for actual, wanted in zip(rows, expected):
        require(set(actual) == set(wanted), f"CSV columns differ: {path}")
        for key, value in wanted.items():
            if isinstance(value, (int, float)):
                near(float(actual[key]), value, f"CSV value differs: {path}/{key}")
            else:
                require(actual[key] == ("" if value is None else str(value)), f"CSV value differs: {path}/{key}")


def final_audit(data_dir, output, settings, records, reference_dir):
    frozen, summary = read_json(output / "frozen_models.json"), read_json(output / "summary.json")
    require(frozen["settings"] == summary["settings"] == settings and not frozen["test_evaluated_at_freeze"],
            "Frozen settings/test discipline differ")
    expected = {f"{v}/seed_{s}" for v in settings["variants"] for s in settings["seeds"]}
    require(set(frozen["checkpoint_sha256"]) == expected, "Not all six models were frozen")
    require(len(summary["runs"]) == len(expected) and
            {f"{r['variant']}/seed_{r['seed']}" for r in summary["runs"]} == expected,
            "Summary run coverage differs")
    require(frozen["dev_results"] == [dict(variant=r["variant"], seed=r["seed"], bce=r["dev"]["model"]["bce"])
                                      for r in records], "Frozen dev results differ")
    frozen_time = datetime.fromisoformat(frozen["frozen_at_utc"]).timestamp()
    tests, scores = {}, {}
    for record in records:
        variant, seed = record["variant"], record["seed"]
        path, directory = output / variant / f"seed_{seed}", data_dir / f"seed_{seed}"
        require(digest(path / "best.pt") == frozen["checkpoint_sha256"][f"{variant}/seed_{seed}"], "Frozen checkpoint changed")
        require((path / "test_metrics.json").stat().st_mtime+.001 >= frozen_time, "Test evaluated before model freeze")
        test = read_json(path / "test_metrics.json")
        require(test["input_sha256"] == provenance(directory, include_test=True), "Test dataset hashes differ")
        source = load_partition(directory, "test", len(np.load(directory / "profiles.npy", mmap_mode="r")))
        saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        require(test["checkpoint_epoch"] == saved["epoch"], "Wrong test checkpoint epoch")
        model = restore(saved, variant)
        with np.load(path / "test_predictions.npz", allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["row_indices"], source["row_indices"])
            np.testing.assert_array_equal(pred["target"], source["target"])
            require(metrics(pred["logit"], pred["target"]) == test["model"], "Test metrics differ from predictions")
            np.testing.assert_allclose(pred["expected_outcome"], np.exp(-np.logaddexp(0., -pred["logit"])))
            actual = predict_logits(model, torch.from_numpy(np.load(directory / "profiles.npy")),
                                    tensor_partition(source), settings["batch_size"])
            np.testing.assert_allclose(pred["logit"], actual, rtol=1e-5, atol=1e-5)
        prior = saved["train_prior"]
        require(test["constant_baseline"] == metrics(np.full(len(source["target"]), math.log(prior/(1-prior))),
                                                     source["target"]), "Test constant baseline differs")
        tests[variant, seed] = test
        scores[variant, seed] = dict(train=record["train"]["model"], dev=record["dev"]["model"], test=test["model"])
        listed = [row for row in summary["runs"] if row["variant"] == variant and row["seed"] == seed]
        require(len(listed) == 1 and all(listed[0][split] == scores[variant, seed][split]
                                       for split in ("train", "dev", "test")), "Summary run metrics differ")
    rows = {row["model"]: row for row in summary["comparison"]}
    for variant in settings["variants"]:
        name = "Attention + " + ("PMA" if variant == "pma" else "mean pooling")
        require(rows[name]["parameter_count"] == EXPECTED_PARAMETERS[variant], "Comparison parameter count differs")
        check_comparison(rows[name], [scores[variant, seed] for seed in settings["seeds"]])
    for paired in summary["paired_pma_minus_mean"]:
        for split in ("train", "dev", "test"):
            for metric, key in (("bce", "bce"), ("decisive_accuracy", "accuracy")):
                a, b = scores["pma", paired["seed"]][split][metric], scores["mean", paired["seed"]][split][metric]
                if a is None or b is None:
                    require(paired[f"{split}_{key}_difference"] is None, "Missing paired accuracy differs")
                else:
                    near(paired[f"{split}_{key}_difference"], a-b, "Paired difference differs")
    require(len(summary["paired_pma_minus_mean"]) == len(settings["seeds"]) and
            {r["seed"] for r in summary["paired_pma_minus_mean"]} == set(settings["seeds"]),
            "Paired seed coverage differs")
    # Validate references independently, including the identity of every test split.
    references = (("MLP mean pooling", reference_dir / "test_summary.json", True),
                  ("Linear logistic", reference_dir / "linear_baseline/summary.json", False))
    expected_names = {"Attention + mean pooling", "Attention + PMA", "Constant baseline"}
    expected_names.update(name for name, file, _ in references if file.exists())
    require(set(rows) == expected_names and len(rows) == len(summary["comparison"]), "Comparison model coverage differs")
    require(rows["Constant baseline"]["parameter_count"] == 1, "Constant baseline parameter count differs")
    for name, file, mlp in references:
        if name not in rows:
            continue
        require(rows[name]["parameter_count"] == (44962 if mlp else 508), "Reference parameter count differs")
        previous, values = read_json(file), []
        require(len(previous["results"]) == len(settings["seeds"]) and
                {r["seed"] for r in previous["results"]} == set(settings["seeds"]), "Reference seed coverage differs")
        for item in previous["results"]:
            result = item["metrics"] if mlp else item
            require(result["input_sha256"] == tests["mean", item["seed"]]["input_sha256"], "Reference data differs")
            path = (reference_dir / previous["configuration"] if mlp else reference_dir / "linear_baseline") / f"seed_{item['seed']}"
            fit = read_json(path / "metrics.json")
            values.append(dict(train=fit["train"]["model"], dev=fit["dev"]["model"], test=result["model"]))
        check_comparison(rows[name], values)
    baseline = [dict(train=r["train"]["constant_baseline"], dev=r["dev"]["constant_baseline"],
                     test=tests["mean", r["seed"]]["constant_baseline"]) for r in records if r["variant"] == "mean"]
    check_comparison(rows["Constant baseline"], baseline)
    check_csv(output / "comparison.csv", summary["comparison"])
    check_csv(output / "paired_differences.csv", summary["paired_pma_minus_mean"])
    return dict(frozen_checkpoints_verified=True, test_predictions_replayed=True,
                comparison_and_paired_statistics_verified=True, matching_references_verified=True)


def audit(data_dir, output, *, require_complete=False, reference_dir=ROOT / "outputs"):
    data_dir, output, reference_dir = Path(data_dir), Path(output), Path(reference_dir)
    settings = read_json(output / "config.json")
    require(settings == read_json(ROOT / "attention_config.json"), "Agreed fixed settings changed")
    torch.set_num_threads(settings["threads"])
    optimizer_excludes_biases()
    capacity = capacity_audit(data_dir, output, settings)
    records, missing = [], []
    for seed in settings["seeds"]:
        hashes = provenance(data_dir / f"seed_{seed}")
        for variant in settings["variants"]:
            path = output / variant / f"seed_{seed}"
            if (path / "metrics.json").exists():
                records.append(audit_run(path, training_config(settings, variant, seed), hashes))
            else:
                missing.append(f"{variant}/seed_{seed}")
    progress = read_json(output / "progress.json") if (output / "progress.json").exists() else {}
    complete = not missing and progress.get("test_evaluated") is True
    if require_complete:
        require(complete, f"Experiment incomplete: {len(records)}/6 runs; test evaluated={progress.get('test_evaluated', False)}")
    final = final_audit(data_dir, output, settings, records, reference_dir) if complete else None
    result = dict(status="passed" if complete else "partial_passed", completed_runs=len(records), expected_runs=6,
        missing_or_running=missing, capacity_runs_verified=capacity, same_seed_input_hashes_verified=True,
        matrix_l2_queries_included_bias_layernorm_excluded=True, checkpoint_and_early_stopping_verified=True,
        test_data_opened_by_audit=complete, final=final)
    write_json(output / "training_audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/attention_pooling")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit(args.data_dir, args.output_dir, require_complete=args.require_complete, reference_dir=args.reference_dir)
    print(f"{result['status']}: {result['completed_runs']}/6 runs; {result['capacity_runs_verified']} capacity fits verified; "
          f"test replay={result['final'] is not None}")


if __name__ == "__main__":
    main()
