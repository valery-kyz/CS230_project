"""Audit the balanced-1024 PMA fits and their matched batch-256 comparison.

Partial mode validates completed fits without reading test arrays. Test replay
and summary checks run only after progress.json marks all test evaluation done.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path

import numpy as np
import torch

from .attention_audit import check_comparison, check_csv, check_l2, restore
from .audit import near, optimizer_excludes_biases, require
from .pma_batch import train_config
from .train import (ROOT, digest, load_partition, load_profiles, metrics, minibatches,
                    predict_logits, provenance, read_json, tensor_partition, write_json)


def read_history(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def is_true(value):
    return str(value).lower() in ("true", "1")


def audit_run(path, expected, hashes, source_train):
    metadata = read_json(path / "config.json")
    result = read_json(path / "metrics.json")
    saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    require(metadata["training"] == saved["training"] == expected, "Training/checkpoint settings differ")
    require(metadata["input_sha256"] == saved["input_sha256"] == hashes and "test.npz" not in hashes,
            "Training inputs differ or include test")
    require(metadata["parameter_count"] == 95298 and metadata["context_features"] == []
            and not metadata["test_used_during_training"] and not result["test_evaluated"],
            "Model count, context, or test isolation differs")
    require(metadata["checkpoint_selection_interval"] == 4, "Wrong checkpoint selection cadence")
    model = restore(saved, "pma")
    check_l2(model, expected["l2"])
    count = len(source_train["target"])
    order = torch.randperm(count, generator=torch.Generator().manual_seed(expected["seed"]))
    batches = minibatches(order, expected["batch_size"], balanced=True)
    sizes = [len(batch) for batch in batches]
    np.testing.assert_array_equal(torch.cat(batches).numpy(), order.numpy())
    require(len(np.unique(torch.cat(batches).numpy())) == count and sum(sizes) == count,
            "Balanced batches omit or repeat training examples")
    require(len(batches) == math.ceil(count/1024) and max(sizes)-min(sizes) <= 1 and max(sizes) <= 1024,
            "Balanced batching policy differs")
    if count == 84060:
        require(len(batches) == 83 and set(sizes) == {1012, 1013}, "Unexpected actual batch sizes")
    history = read_history(path / "history.csv")
    epochs = [int(row["epoch"]) for row in history]
    require(epochs == list(range(len(history))), "History epochs are not contiguous")
    eligible, values = [], []
    for row in history:
        epoch = int(row["epoch"])
        require(int(row["optimizer_steps"]) == epoch*len(batches), "Wrong cumulative optimizer steps")
        candidate = epoch == 0 or epoch % 4 == 0 or epoch == expected["epochs"]
        require(is_true(row["checkpoint_eligible"]) == candidate, "Wrong checkpoint eligibility")
        if candidate:
            eligible.append(epoch)
        for key in ("train_bce", "dev_bce", "train_l2_penalty", "train_objective", "train_logit_mean",
                    "train_logit_std", "dev_logit_mean", "dev_logit_std", "train_mean_prediction", "dev_mean_prediction"):
            require(math.isfinite(float(row[key])), f"Nonfinite history diagnostic: {key}")
        require(float(row["train_l2_penalty"]) >= 0 and float(row["train_logit_std"]) >= 0
                and float(row["dev_logit_std"]) >= 0, "Negative penalty/standard deviation")
        require(0 <= float(row["train_mean_prediction"]) <= 1 and 0 <= float(row["dev_mean_prediction"]) <= 1,
                "Invalid mean prediction")
        near(float(row["train_objective"]), float(row["train_bce"])+float(row["train_l2_penalty"]),
             "Regularized training objective differs")
        values.append(float(row["dev_bce"]))
    best = min(eligible, key=values.__getitem__)
    require(saved["epoch"] == result["best_epoch"] == best, "Checkpoint is not best eligible dev epoch")
    require(saved["optimizer_steps"] == result["best_optimizer_steps"] == best*len(batches),
            "Selected optimizer-step count differs")
    require(result["last_epoch"] == epochs[-1] and result["optimizer_steps"] == result["final_optimizer_steps"]
            == epochs[-1]*len(batches), "Final pass/update count differs")
    previous, stale, stopping = math.inf, 0, None
    for epoch in eligible:
        value = values[epoch]
        if epoch == 0 or value < previous-expected["min_delta"]:
            previous, stale = value, 0
        else:
            stale += 1
            if stale >= expected["patience"]:
                stopping = epoch
                break
    require(epochs[-1] == (expected["epochs"] if stopping is None else stopping),
            "Early stopping differs from twelve eligible evaluations")
    for split in ("train", "dev"):
        near(result[split]["model"]["bce"], float(history[best][f"{split}_bce"]), "Selected BCE differs from history")
        score = result[split]["model"]
        require(score["examples"] == score["wins"]+score["ties"]+score["losses"]
                and score["decisive_examples"] == score["wins"]+score["losses"], "Outcome counts differ")
    require(result["train"]["model"]["examples"] == count, "Training rows were filtered")
    penalty = .5*expected["l2"]*sum(float(p.detach().double().square().sum())
                                  for p in model.parameters() if p.ndim >= 2)
    require(math.isclose(penalty, float(history[best]["train_l2_penalty"]), rel_tol=2e-6, abs_tol=2e-7),
            "Logged L2 penalty differs from selected matrix parameters")
    return dict(seed=expected["seed"], batches_per_epoch=len(batches), minimum_batch_size=min(sizes),
                maximum_batch_size=max(sizes), metrics=result)


def audit_jitter(old_history, new_history, old_steps, actual):
    old_x = np.array([int(row.get("optimizer_steps", int(row["epoch"])*old_steps)) for row in old_history])
    new_x = np.array([int(row["optimizer_steps"]) for row in new_history])
    grid = np.arange(2*old_steps, min(old_x[-1], new_x[-1])+1, old_steps)
    require(actual["observations"] == len(grid) and actual["interval_updates"] == old_steps,
            "Jitter comparison update grid differs")
    require(actual["common_update_window_start"] == (int(grid[0]) if len(grid) else None)
            and actual["common_update_window_end"] == (int(grid[-1]) if len(grid) else None),
            "Jitter comparison window differs")
    for split in ("train", "dev"):
        for regime, rows, x in (("batch256", old_history, old_x), ("batch1024", new_history, new_x)):
            interpolated = np.interp(grid, x, [float(row[f"{split}_bce"]) for row in rows])
            changes = np.diff(interpolated)
            wanted = dict(change_rms=float(np.sqrt(np.mean(changes**2))) if len(changes) else None,
                change_std=float(np.std(changes, ddof=1)) if len(changes)>1 else None,
                maximum_absolute_change=float(np.max(np.abs(changes))) if len(changes) else None)
            for key, value in wanted.items():
                obtained = actual[f"{regime}_{split}_{key}"]
                if value is None:
                    require(obtained is None, "Missing jitter statistic differs")
                else:
                    near(obtained, value, "Jitter statistic differs")


def final_audit(data_dir, output, settings, records, reference_dir):
    frozen = read_json(output / "frozen_models.json")
    summary = read_json(output / "summary.json")
    require(frozen["settings"] == summary["settings"] == settings and not frozen["test_evaluated_at_freeze"],
            "Frozen settings or test isolation differs")
    require(set(frozen["checkpoint_sha256"]) == {str(seed) for seed in settings["seeds"]},
            "All three models must be frozen")
    require(frozen["dev_results"] == {str(r["seed"]): r["metrics"]["dev"]["model"]["bce"] for r in records},
            "Frozen dev results differ")
    for key in ("runs", "paired_1024_minus_256", "optimizer_step_jitter"):
        require(len(summary[key]) == len(settings["seeds"]) and {r["seed"] for r in summary[key]} == set(settings["seeds"]),
                f"Summary seed coverage differs: {key}")
    frozen_time = datetime.fromisoformat(frozen["frozen_at_utc"]).timestamp()
    old_scores, new_scores = [], []
    for record in records:
        seed, fitted = record["seed"], record["metrics"]
        directory, path, old_path = data_dir / f"seed_{seed}", output / f"seed_{seed}", reference_dir / f"seed_{seed}"
        require(digest(path / "best.pt") == frozen["checkpoint_sha256"][str(seed)], "Frozen checkpoint changed")
        require((path / "test_metrics.json").stat().st_mtime+.001 >= frozen_time, "Test metrics predate model freeze")
        test = read_json(path / "test_metrics.json")
        old_fit, old_test = read_json(old_path / "metrics.json"), read_json(old_path / "test_metrics.json")
        require(test["input_sha256"] == old_test["input_sha256"] == provenance(directory, include_test=True),
                "New/old test splits or preprocessing differ")
        saved = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        require(test["checkpoint_epoch"] == saved["epoch"], "Test used wrong selected epoch")
        profiles, _, _ = load_profiles(directory)
        source = load_partition(directory, "test", len(profiles))
        model = restore(saved, "pma")
        with np.load(path / "test_predictions.npz", allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["row_indices"], source["row_indices"])
            np.testing.assert_array_equal(pred["target"], source["target"])
            require(metrics(pred["logit"], pred["target"]) == test["model"], "Test metrics do not match predictions")
            np.testing.assert_allclose(pred["expected_outcome"], np.exp(-np.logaddexp(0., -pred["logit"])))
            replay = predict_logits(model, torch.from_numpy(profiles), tensor_partition(source), settings["batch_size"])
            np.testing.assert_allclose(pred["logit"], replay, rtol=1e-5, atol=1e-5)
        prior = saved["train_prior"]
        require(test["constant_baseline"] == metrics(np.full(len(source["target"]), math.log(prior/(1-prior))), source["target"]),
                "Test constant baseline differs")
        old = dict(train=old_fit["train"]["model"], dev=old_fit["dev"]["model"], test=old_test["model"])
        new = dict(train=fitted["train"]["model"], dev=fitted["dev"]["model"], test=test["model"])
        old_scores.append(old)
        new_scores.append(new)
        listed = next(r for r in summary["runs"] if r["seed"] == seed)
        require(all(listed[split] == new[split] for split in ("train", "dev", "test")), "Summary model metrics differ")
        require(all(listed[key] == fitted[key] for key in ("best_epoch", "last_epoch", "best_optimizer_steps", "final_optimizer_steps")),
                "Summary pass/update fields differ")
        paired = next(r for r in summary["paired_1024_minus_256"] if r["seed"] == seed)
        for split in ("train", "dev", "test"):
            for metric, key in (("bce", "bce"), ("decisive_accuracy", "accuracy")):
                near(paired[f"{split}_{key}_difference"], new[split][metric]-old[split][metric], "Paired metric difference differs")
        jitter = next(r for r in summary["optimizer_step_jitter"] if r["seed"] == seed)
        audit_jitter(read_history(old_path / "history.csv"), read_history(path / "history.csv"),
                     math.ceil(fitted["train"]["model"]["examples"]/256), jitter)
    rows = {row["model"]: row for row in summary["comparison"]}
    require(set(rows) == {"PMA batch 256", "PMA balanced batch 1024"} and len(rows) == len(summary["comparison"]),
            "Comparison model coverage differs")
    for name, scores in (("PMA batch 256", old_scores), ("PMA balanced batch 1024", new_scores)):
        require(rows[name]["parameter_count"] == 95298, "Comparison parameter count differs")
        check_comparison(rows[name], scores)
    for name, values in (("comparison.csv", summary["comparison"]), ("paired_differences.csv", summary["paired_1024_minus_256"]),
                         ("jitter.csv", summary["optimizer_step_jitter"])):
        check_csv(output / name, values)
    return dict(all_three_checkpoints_frozen_before_test=True, test_predictions_replayed=True,
                matching_old_new_test_data_verified=True, aggregate_paired_and_jitter_statistics_verified=True)


def audit(data_dir, output, *, require_complete=False, reference_dir=ROOT / "outputs/attention_pooling/pma"):
    data_dir, output, reference_dir = Path(data_dir), Path(output), Path(reference_dir)
    settings = read_json(output / "config.json")
    require(settings == read_json(ROOT / "pma_batch_config.json"), "Fixed experiment settings differ")
    require(settings["batch_size"] == 1024 and settings["balanced_batches"] is True
            and settings["selection_interval"] == 4 and settings["epochs"] == 400 and settings["patience"] == 12,
            "New batch regime or selection/update budget differs")
    torch.set_num_threads(settings["threads"])
    optimizer_excludes_biases()
    records, missing = [], []
    fixed = ("model_config", "dropout", "l2", "learning_rate", "patience", "min_delta", "threads", "device", "seed")
    for seed in settings["seeds"]:
        directory, path = data_dir / f"seed_{seed}", output / f"seed_{seed}"
        expected = train_config(settings, seed)
        previous = read_json(reference_dir / f"seed_{seed}" / "config.json")
        require(previous["training"]["batch_size"] == 256 and previous["training"]["epochs"] == 100,
                "Reference is not the existing batch-256 PMA experiment")
        require(all(previous["training"][key] == expected[key] for key in fixed), "Fixed controls changed from batch256")
        hashes = provenance(directory)
        require(previous["input_sha256"] == hashes, "Existing reference data hashes differ")
        if (path / "metrics.json").exists():
            source_train = load_partition(directory, "train", len(np.load(directory / "profiles.npy", mmap_mode="r")))
            records.append(audit_run(path, expected, hashes, source_train))
        else:
            missing.append(seed)
    progress = read_json(output / "progress.json") if (output / "progress.json").exists() else {}
    complete = not missing and progress.get("test_evaluated") is True
    if require_complete:
        require(complete, f"Batch experiment incomplete: {len(records)}/3 fits; test evaluated={progress.get('test_evaluated', False)}")
    final = final_audit(data_dir, output, settings, records, reference_dir) if complete else None
    result = dict(status="passed" if complete else "partial_passed", completed_runs=len(records), expected_runs=3,
        missing_or_running=missing, parameters=95298, balanced_batches_and_all_row_coverage_verified=bool(records),
        optimizer_steps_and_candidate_selection_verified=bool(records), fixed_controls_and_input_hashes_verified=True,
        test_data_opened_by_audit=complete, final=final, runs=records)
    write_json(output / "training_audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/pma_batch_1024")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs/attention_pooling/pma")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit(args.data_dir, args.output_dir, require_complete=args.require_complete, reference_dir=args.reference_dir)
    print(f"{result['status']}: {result['completed_runs']}/3 balanced-batch PMA fits; test replay={result['final'] is not None}")


if __name__ == "__main__":
    main()
