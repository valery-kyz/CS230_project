"""Audit completed training runs without opening test data during a live sweep.

After progress.json marks test evaluation complete, also verify the frozen
dev-only selection and selected test predictions. Dataset preparation has its
own independent verification report; this command audits training artifacts.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from .network import StintMLP
from .train import ROOT, digest, metrics, provenance, read_json, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12), message)


def optimizer_excludes_biases():
    """Check actual Adam group construction rather than its descriptive metadata."""
    tree = ast.parse((ROOT / "train.py").read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "Adam"]
    require(len(calls) == 1 and isinstance(calls[0].args[0], ast.List), "Unexpected Adam construction")
    groups = calls[0].args[0].elts
    require(len(groups) == 2, "Adam should have two parameter groups")
    expected = (("p.ndim >= 2", "config['l2']"), ("p.ndim < 2", "0.0"))
    for group, (condition, decay) in zip(groups, expected):
        require(isinstance(group, ast.Dict), "Unexpected Adam group")
        entries = {key.value: value for key, value in zip(group.keys, group.values)}
        parameters = entries["params"]
        require(isinstance(parameters, ast.ListComp), "Unexpected parameter selection")
        require(len(parameters.generators) == 1 and len(parameters.generators[0].ifs) == 1,
                "Unexpected parameter grouping")
        require(ast.dump(parameters.generators[0].ifs[0]) == ast.dump(ast.parse(condition, mode="eval").body),
                "L2 parameter group dimension policy changed")
        require(ast.dump(entries["weight_decay"]) == ast.dump(ast.parse(decay, mode="eval").body),
                "Unexpected L2 coefficient for a parameter group")
    return True


def audit_run(run_dir, expected, input_hashes):
    configuration = read_json(run_dir / "config.json")
    measured = read_json(run_dir / "metrics.json")
    checkpoint = torch.load(run_dir / "best.pt", weights_only=True, map_location="cpu")
    require(configuration["training"] == expected, f"Wrong training configuration: {run_dir}")
    require(checkpoint["training"] == expected, f"Wrong checkpoint configuration: {run_dir}")
    require(configuration["parameter_count"] == 44962, f"Wrong parameter count: {run_dir}")
    require(configuration["context_features"] == [], f"Unexpected context: {run_dir}")
    require(configuration["test_used_during_training"] is False and measured["test_evaluated"] is False,
            f"Test used during a training run: {run_dir}")
    require(configuration["input_sha256"] == input_hashes == checkpoint["input_sha256"],
            f"Input hashes differ across matching splits or artifacts: {run_dir}")
    require("test.npz" not in input_hashes, f"Test opened for training provenance: {run_dir}")
    model = StintMLP(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    require(sum(p.numel() for p in model.parameters()) == 44962, f"Wrong checkpoint widths: {run_dir}")
    require(model.scorer[0].in_features == 128, f"Context width still present: {run_dir}")
    require([layer.p for layer in model.modules() if isinstance(layer, torch.nn.Dropout)]
            == [expected["dropout"]] * 2, f"Wrong dropout layers: {run_dir}")
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), f"Nonfinite parameters: {run_dir}")
    with (run_dir / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    require(epochs == list(range(len(history))), f"History epochs are not contiguous: {run_dir}")
    values = [float(row["dev_bce"]) for row in history]
    require(all(math.isfinite(value) for value in values), f"Nonfinite dev BCE: {run_dir}")
    best_epoch = min(range(len(values)), key=values.__getitem__)
    require(best_epoch == checkpoint["epoch"] == measured["best_epoch"], f"Checkpoint is not best dev epoch: {run_dir}")
    require(epochs[-1] == measured["last_epoch"], f"Last epoch mismatch: {run_dir}")
    near(measured["dev"]["model"]["bce"], values[best_epoch], f"Saved dev metrics differ from best history: {run_dir}")
    near(measured["train"]["model"]["bce"], float(history[best_epoch]["train_bce"]),
         f"Saved train metrics differ from best history: {run_dir}")
    patience_best, stale, stopping_epoch = math.inf, 0, None
    for epoch, value in enumerate(values):
        if epoch == 0 or value < patience_best - expected["min_delta"]:
            patience_best, stale = value, 0
        else:
            stale += 1
            if stale >= expected["patience"]:
                stopping_epoch = epoch
                break
    require(epochs[-1] == (expected["epochs"] if stopping_epoch is None else stopping_epoch),
            f"Early stopping does not match patience/min_delta: {run_dir}")
    for split in ("train", "dev"):
        score = measured[split]["model"]
        require(score["examples"] == score["wins"] + score["ties"] + score["losses"],
                f"Outcome counts do not add up: {run_dir}/{split}")
        require(score["decisive_examples"] == score["wins"] + score["losses"],
                f"Accuracy includes tied stints: {run_dir}/{split}")
    return dict(configuration=run_dir.parent.name, seed=expected["seed"], dropout=expected["dropout"],
                l2=expected["l2"], best_epoch=best_epoch, last_epoch=epochs[-1],
                dev_bce=measured["dev"]["model"]["bce"])


def audit_selected_tests(output, data_dir, settings, records):
    selection = read_json(output / "selection.json")
    summary = read_json(output / "test_summary.json")
    rankings = []
    for configuration in sorted({row["configuration"] for row in records}):
        matches = [row for row in records if row["configuration"] == configuration]
        values = [row["dev_bce"] for row in matches]
        rankings.append(dict(configuration=configuration, dev_bce_mean=statistics.mean(values),
                             dev_bce_std=statistics.stdev(values)))
    rankings.sort(key=lambda row: (row["dev_bce_mean"], row["configuration"]))
    chosen = rankings[0]["configuration"]
    require(selection["selected_configuration"] == chosen == summary["configuration"],
            "Selection does not minimize mean dev BCE")
    require(selection["test_evaluated_at_selection"] is False, "Test was used before selection")
    require(selection["seeds"] == settings["seeds"], "Wrong selection seeds")
    require([row["configuration"] for row in selection["ranking"]]
            == [row["configuration"] for row in rankings], "Ranking ordering differs from dev metrics")
    for actual, expected in zip(selection["ranking"], rankings):
        near(actual["dev_bce_mean"], expected["dev_bce_mean"], "Wrong mean dev BCE")
        near(actual["dev_bce_std"], expected["dev_bce_std"], "Wrong dev BCE standard deviation")
    selected_at = datetime.fromisoformat(selection["selected_at_utc"]).timestamp()
    test_bces = []
    for seed in settings["seeds"]:
        run_dir = output / chosen / f"seed_{seed}"
        require(digest(run_dir / "best.pt") == selection["checkpoint_sha256"][str(seed)],
                "Selected checkpoint changed after selection")
        require((run_dir / "test_metrics.json").stat().st_mtime + .001 >= selected_at,
                "Test metrics predate frozen selection")
        result = read_json(run_dir / "test_metrics.json")
        require(result["input_sha256"] == provenance(data_dir / f"seed_{seed}", include_test=True),
                f"Selected test provenance differs from dataset: seed {seed}")
        checkpoint = torch.load(run_dir / "best.pt", weights_only=True, map_location="cpu")
        require(result["checkpoint_epoch"] == checkpoint["epoch"], f"Test used wrong checkpoint: seed {seed}")
        with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as archive:
            row_indices, target, logits = archive["row_indices"], archive["target"], archive["logit"]
            recomputed = metrics(logits, target)
            np.testing.assert_allclose(archive["expected_outcome"], np.exp(-np.logaddexp(0., -logits)))
        # Open only selected test partitions, and only after the whole sweep is complete.
        with np.load(data_dir / f"seed_{seed}" / "test.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(row_indices, archive["row_indices"])
            np.testing.assert_array_equal(target, archive["target"])
        require(recomputed == result["model"], f"Test metrics differ from predictions: seed {seed}")
        prior = checkpoint["train_prior"]
        baseline = metrics(np.full(len(target), math.log(prior / (1-prior))), target)
        require(baseline == result["constant_baseline"], f"Wrong test constant baseline: seed {seed}")
        listed = [row["metrics"] for row in summary["results"] if row["seed"] == seed]
        require(listed == [result], f"Test summary differs from per-run metrics: seed {seed}")
        test_bces.append(recomputed["bce"])
    for name in ("test_metrics.json", "test_predictions.npz"):
        require(all(path.parent.parent.name == chosen for path in output.glob(f"config_*/seed_*/{name}")),
                "Unselected configurations have test artifacts")
    near(summary["test_bce_mean"], statistics.mean(test_bces), "Wrong mean test BCE")
    near(summary["test_bce_std"], statistics.stdev(test_bces), "Wrong test BCE standard deviation")
    return dict(selected_configuration=chosen, mean_test_bce=statistics.mean(test_bces),
                test_bce_std=statistics.stdev(test_bces), frozen_checkpoint_hashes_verified=True)


def audit(data_dir, output, *, require_complete=False):
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    settings = read_json(output / "sweep_config.json")
    progress = read_json(output / "progress.json")
    completed, missing = [], []
    require(settings["seeds"] == [42, 43, 44] and settings["dropouts"] == [0., .1, .3]
            and settings["l2_coefficients"] == [.0001, .001, .01], "Unexpected agreed sweep grid")
    fixed = dict(model_config=dict(feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
                                   head_hidden_dims=[64, 32]), epochs=100, batch_size=256,
                 learning_rate=.001, patience=12, min_delta=.0001, device="cpu")
    require(all(settings[key] == value for key, value in fixed.items()), "Agreed fixed settings changed")
    optimizer_checked = optimizer_excludes_biases()
    hashes = {seed: provenance(data_dir / f"seed_{seed}") for seed in settings["seeds"]}
    index = 0
    for dropout in settings["dropouts"]:
        for l2 in settings["l2_coefficients"]:
            index += 1
            configuration = f"config_{index:02d}"
            for seed in settings["seeds"]:
                run_dir = output / configuration / f"seed_{seed}"
                if not (run_dir / "metrics.json").exists():
                    missing.append(f"{configuration}/seed_{seed}")
                    continue
                expected = {key: settings[key] for key in ("model_config", "epochs", "batch_size",
                            "learning_rate", "patience", "min_delta", "threads", "device")}
                expected.update(seed=seed, dropout=dropout, l2=l2)
                completed.append(audit_run(run_dir, expected, hashes[seed]))
    is_complete = progress.get("test_evaluated") is True and not missing
    if require_complete:
        require(is_complete, f"Sweep incomplete: {len(completed)}/27 runs, test evaluated={progress.get('test_evaluated')}")
    selected_test_audit = audit_selected_tests(output, data_dir, settings, completed) if is_complete else None
    result = dict(status="passed" if is_complete else "partial_passed", completed_runs=len(completed),
                  expected_runs=27, missing_or_running=missing, l2_excludes_biases_verified=optimizer_checked,
                  parameter_count=44962, context_features=[], same_seed_dataset_hashes_verified=True,
                  best_checkpoint_and_early_stopping_verified=True,
                  test_data_opened_by_audit=is_complete, selected_test_audit=selected_test_audit, runs=completed)
    write_json(output / "training_audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit(args.data_dir, args.output_dir, require_complete=args.require_complete)
    print(f"{result['status']}: {result['completed_runs']}/27 training runs verified; "
          f"selected test results verified={result['selected_test_audit'] is not None}")


if __name__ == "__main__":
    main()
