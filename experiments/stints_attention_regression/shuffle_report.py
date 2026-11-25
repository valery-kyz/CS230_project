"""Compare the two matched attention runs on the once-shuffled stint split."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np

RUNS = (("players_only", "attention_players_only", False),
        ("with_context", "attention_with_context", True))


def _read(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON value in {path}: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            reject(value)
        return number

    return json.loads(Path(path).read_text(), parse_constant=reject, parse_float=finite_float)


def _number(value, name, *, nonnegative=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (nonnegative and value < 0)):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
    return float(value)


def _history(path):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records or not {"epoch", "mse", "val_mse"} <= set(records[0]):
        raise ValueError(f"Missing unweighted learning curves: {path}")
    values = np.asarray([[float(row[key]) for key in ("epoch", "mse", "val_mse")]
                         for row in records], dtype=float)
    if (not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values[:, 0] != np.floor(values[:, 0]))
            or np.any(np.diff(values[:, 0]) <= 0)):
        raise ValueError(f"Invalid or nonfinite learning curves: {path}")
    values[:, 0] += 1
    return values


def _improvement(mse, baseline):
    return (baseline - mse) / baseline if baseline > 0 else None


def _load_run(root, label, folder, use_context):
    directory = root / folder
    for name in ("config.json", "metrics.json", "history.csv"):
        if not (directory / name).is_file():
            raise ValueError(f"Both completed runs are required; missing {directory / name}")
    config, metrics = _read(directory / "config.json"), _read(directory / "metrics.json")
    if (config.get("objective") != "point_difference"
            or config.get("model_config", {}).get("use_context", False) is not use_context):
        raise ValueError(f"{folder}: wrong regression objective or context setting")
    if (config.get("split_policy") != "random_stint_once" or config.get("shuffle_once") is not True
            or config.get("training_order") != "fixed"
            or config.get("shuffle_each_epoch") is not False
            or config.get("training_rows_shuffled_each_epoch") is not False
            or config.get("training_shuffle_mode") != "preserve_input_order"):
        raise ValueError(f"{folder}: require a once-shuffled random stint split and fixed epoch order")
    identifier = config.get("split_manifest_id", "")
    if (not isinstance(identifier, str) or len(identifier) != 64
            or any(character not in "0123456789abcdef" for character in identifier)):
        raise ValueError(f"{folder}: invalid split_manifest_id")
    if not isinstance(config.get("input_sha256"), dict) or not config["input_sha256"]:
        raise ValueError(f"{folder}: missing input data hashes")
    if (config.get("test_used_during_training") is not False
            or metrics.get("test_evaluated") is not False
            or "test" in metrics
            or config.get("checkpoint_metric") != "val_mse"
            or metrics.get("checkpoint_metric") != "val_mse"):
        raise ValueError(f"{folder}: require dev-MSE selection without test evaluation")
    history = _history(directory / "history.csv")
    best_epoch = metrics["best_epoch"]
    if (isinstance(best_epoch, bool) or not isinstance(best_epoch, int)
            or best_epoch not in history[:, 0]):
        raise ValueError(f"{folder}: selected checkpoint epoch is absent from history")
    result = dict(run_dir=str(directory), use_context=use_context, best_epoch=best_epoch,
                  epochs_completed=len(history), parameter_count=config["parameter_count"],
                  home_advantage=_number(metrics["home_advantage"], "home advantage"))
    row = dict(model=label, use_context=use_context, best_epoch=best_epoch,
               epochs_completed=len(history), parameter_count=config["parameter_count"])
    for split in ("train", "dev"):
        model, baseline = metrics[split]["model"], metrics[split]["constant_baseline"]
        measured = {key: _number(model[key], f"{label} {split} {key}", nonnegative=True)
                    for key in ("mse", "rmse", "mae")}
        reference = {key: _number(baseline[key], f"{label} {split} baseline {key}", nonnegative=True)
                     for key in ("mse", "rmse", "mae")}
        improvement = _improvement(measured["mse"], reference["mse"])
        result[split] = dict(**measured, constant_baseline=reference,
                             relative_mse_improvement=improvement)
        row.update({f"{split}_{key}": value for key, value in measured.items()})
        row[f"{split}_constant_mse"] = reference["mse"]
        row[f"{split}_mse_improvement_pct"] = improvement * 100 if improvement is not None else None
    if not math.isclose(result["dev"]["mse"], float(history[history[:, 0] == best_epoch, 2][0]),
                        rel_tol=1e-5, abs_tol=1e-4):
        raise ValueError(f"{folder}: selected checkpoint dev MSE disagrees with history")
    return config, result, row, history


def _validate_matched(first, second, results):
    if (first["data_dir"] != second["data_dir"]
            or first["input_sha256"] != second["input_sha256"]
            or first["split_manifest_id"] != second["split_manifest_id"]):
        raise ValueError("Paired runs must use matching data hashes and split manifest")
    left, right = copy.deepcopy(first), copy.deepcopy(second)
    for config in (left, right):
        config["model_config"].pop("use_context", None)
        config.pop("parameter_count")
    if left != right:
        raise ValueError("Paired runs must have matching configuration except context and parameter count")
    if second["parameter_count"] != first["parameter_count"] + 3:
        raise ValueError("The context variant must add exactly three parameters")
    for split in ("train", "dev"):
        left_baseline = results["players_only"][split]["constant_baseline"]
        right_baseline = results["with_context"][split]["constant_baseline"]
        if any(not math.isclose(left_baseline[key], right_baseline[key], rel_tol=1e-8, abs_tol=1e-8)
               for key in ("mse", "rmse", "mae")):
            raise ValueError("Paired runs disagree on the new split's constant baseline")


def _plot(results, histories, destination, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (label, _, _) in zip(axes, RUNS):
        history, result = histories[label], results[label]
        ax.plot(history[:, 0], history[:, 1], label="Train MSE", color="#276FBF")
        ax.plot(history[:, 0], history[:, 2], label="Dev MSE", color="#D95F02")
        ax.axhline(result["train"]["constant_baseline"]["mse"], color="#276FBF",
                   linestyle=":", linewidth=1, label="Train-mean constant: train")
        ax.axhline(result["dev"]["constant_baseline"]["mse"], color="#D95F02",
                   linestyle=":", linewidth=1, label="Train-mean constant: dev")
        ax.axvline(result["best_epoch"], color="0.5", linestyle="--", linewidth=1,
                   label=f"Best dev-MSE epoch {result['best_epoch']}")
        ax.set(title="Players + starting score/clock" if result["use_context"] else "Players only",
               xlabel="Epoch", ylabel="Unweighted MSE (points²)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Once-shuffled random stint split; fixed epoch order\n"
                 f"Split seed {config['split_seed']}; model seed {config['seed']}")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def report(root, output_dir=None):
    """Report both completed runs without loading models or any dataset arrays."""
    root = Path(root).resolve()
    configs, results, rows, histories = [], {}, [], {}
    for label, folder, context in RUNS:
        config, result, row, history = _load_run(root, label, folder, context)
        configs.append(config)
        results[label], histories[label] = result, history
        rows.append(row)
    _validate_matched(*configs, results)
    config = configs[0]
    players_mse, context_mse = (results[label]["dev"]["mse"] for label in ("players_only", "with_context"))
    summary = dict(
        objective="point_difference", selection_metric="unweighted dev MSE", test_evaluated=False,
        protocol={key: config[key] for key in ("split_policy", "split_seed", "split_manifest_id", "shuffle_once", "training_order")},
        protocol_note="One permutation of all stints followed by random row partitions; this protocol differs from chronological game splits.",
        data_dir=config["data_dir"], input_sha256=config["input_sha256"], model_seed=config["seed"],
        models=results, best_model=min(results, key=lambda label: results[label]["dev"]["mse"]),
        context_minus_players_dev_mse=context_mse - players_mse,
        context_relative_dev_mse_improvement=_improvement(context_mse, players_mse),
    )
    output = Path(output_dir).resolve() if output_dir else root / "report"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(results, histories, output / "learning_curves.png", config)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = report(args.run_root, args.output_dir)
    print(json.dumps(dict(best_model=result["best_model"],
                          context_minus_players_dev_mse=result["context_minus_players_dev_mse"],
                          output_dir=str(args.output_dir or args.run_root / "report")), indent=2))


if __name__ == "__main__":
    main()
