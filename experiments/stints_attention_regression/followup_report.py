"""Compare completed corrected-feature fits without reading models or datasets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_ROOT = EXPERIMENT / "outputs/followup_features_v2"
DEFAULT_ORIGINAL = EXPERIMENT / "outputs/six_seasons_sweep/runs/short_1_garbage_1_dropout_0p1_lr_0p001_seed_42"


def _read(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Completed result is missing: {path}")
    return json.loads(path.read_text())


def _history(path, columns):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"History is empty: {path}")
    values = {name: [float(row[name]) for row in rows] for name in columns}
    if any(not math.isfinite(value) for column in values.values() for value in column):
        raise ValueError(f"History has nonfinite values: {path}")
    return values


def _metric_values(value):
    if (not isinstance(value.get("examples"), int) or value["examples"] < 1
            or any(not isinstance(value.get(name), (int, float)) or not math.isfinite(value[name])
                   or value[name] < 0 for name in ("mse", "rmse", "mae"))):
        raise ValueError("Require finite nonnegative regression metrics and positive example counts")


def _neural(directory, label, corrected):
    metrics, config = _read(directory / "metrics.json"), _read(directory / "config.json")
    if metrics.get("test_evaluated") is not False or metrics.get("checkpoint_metric") != "val_mse":
        raise ValueError(f"Require dev-MSE checkpoint selection without test evaluation: {directory}")
    for split in ("train", "dev"):
        for key in ("model", "constant_baseline"):
            _metric_values(metrics[split][key])
    if corrected:
        manifest = _read(directory / "feature_manifest.json")
        if manifest.get("cleaning_version") != "profiles_v2":
            raise ValueError(f"Corrected run must declare profiles_v2: {directory}")
    return dict(label=label, directory=directory, metrics=metrics, config=config, corrected=corrected)


def _row(label, train, dev, baseline_mse, *, source, corrected, best_epoch=None, penalty=None):
    _metric_values(train)
    _metric_values(dev)
    return dict(model=label, source=str(source), corrected_features=corrected,
                train_examples=train["examples"], dev_examples=dev["examples"],
                train_mse=train["mse"], train_rmse=train["rmse"], train_mae=train["mae"],
                dev_mse=dev["mse"], dev_rmse=dev["rmse"], dev_mae=dev["mae"],
                dev_mse_minus_constant=dev["mse"] - baseline_mse,
                dev_mse_reduction_percent=100 * (baseline_mse - dev["mse"]) / baseline_mse,
                best_epoch=best_epoch, ridge_penalty=penalty)


def _plots(root, rows, neural, memorization, histories):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_regression_report_matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "stints_regression_report_cache"))
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["model"] for row in rows]
    reductions = [row["dev_mse_reduction_percent"] for row in rows]
    colors = ["#98a2b3" if i == 0 else "#7f8fa6" if not row["corrected_features"]
              else "#3c85b5" if "Ridge" in row["model"] else "#29886b" for i, row in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(12.8, 5.6))
    ax.barh(labels, reductions, color=colors, height=.65)
    ax.invert_yaxis()
    ax.axvline(0, color="#667085", linewidth=.8)
    for i, row in enumerate(rows):
        ax.text(max(0, reductions[i]) + .04, i,
                f"{reductions[i]:+.3f}%   MSE {row['dev_mse']:.8f}", va="center", fontsize=9)
    span = max(max(reductions) - min(reductions), 1.)
    ax.set_xlim(min(0, min(reductions)) - .07 * span, max(0, max(reductions)) + .95 * span)
    ax.set(xlabel="Reduction in unweighted dev MSE versus training-mean baseline (%)",
           title="Corrected features and starting-state context")
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), sharey=True)
    for axis, item, history in zip(axes, neural, histories):
        epochs = [value + 1 for value in history["epoch"]]
        axis.plot(epochs, history["mse"], color="#3c85b5", label="Train MSE")
        axis.plot(epochs, history["val_mse"], color="#c46e32", label="Dev MSE")
        best_epoch = item["metrics"]["best_epoch"]
        best_mse = item["metrics"]["dev"]["model"]["mse"]
        baseline = item["metrics"]["dev"]["constant_baseline"]["mse"]
        axis.axhline(baseline, color="#98a2b3", linestyle=":", label="Constant dev MSE")
        axis.axvline(best_epoch, color="#667085", linewidth=.9, linestyle="--", label="Selected epoch")
        axis.scatter([best_epoch], [best_mse], color="#c46e32", zorder=3)
        axis.set(title=f"{item['label']}\nBest epoch {best_epoch}; dev MSE {best_mse:.8f}", xlabel="Epoch")
        axis.grid(alpha=.18)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Unweighted point-difference MSE")
    fig.tight_layout()
    fig.savefig(root / "learning_curves.png", dpi=170)
    plt.close(fig)

    history = _history(root / "memorization/history.csv", ("step", "mse"))
    if any(value < 0 for value in history["mse"]):
        raise ValueError("Memorization MSE must be nonnegative")
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(history["step"], [max(value, 1e-12) for value in history["mse"]], marker="o", color="#29886b")
    axis.axhline(memorization["criteria"]["mse_at_most"], linestyle="--", color="#667085", label="Diagnostic MSE threshold")
    axis.scatter([memorization["best_step"]], [max(memorization["best_mse"], 1e-12)], color="#c46e32", zorder=3)
    axis.set(yscale="log", xlabel="Full-batch optimizer updates", ylabel="Training-subset MSE (log scale)",
             title=f"Memorization of {memorization['examples']} training stints\n"
                   f"Best MSE {memorization['best_mse']:.8f} at update {memorization['best_step']}")
    axis.text(.02, .03, "Optimization diagnostic; no generalization estimate", transform=axis.transAxes, fontsize=9)
    axis.legend(fontsize=8)
    axis.grid(alpha=.18, which="both")
    fig.tight_layout()
    fig.savefig(root / "memorization_curve.png", dpi=170)
    plt.close(fig)


def report(root=DEFAULT_ROOT, original_reference=None):
    """Write a completed comparison; False explicitly omits the old reference."""
    root = Path(root).resolve()
    reference = DEFAULT_ORIGINAL if original_reference is None else original_reference
    neural = [
        _neural(root / "attention_players_only", "Attention: players only", True),
        _neural(root / "attention_with_context", "Attention: starting context", True),
    ]
    if not all(item["config"].get("model_config", {}).get("use_context", False) == expected
               for item, expected in zip(neural, (False, True))):
        raise ValueError("Neural run directories do not match their declared context settings")
    base_config, context_config = (item["config"] for item in neural)
    matched_fields = ("seed", "shuffle_seed", "shuffle_each_epoch", "epochs", "batch_size", "learning_rate", "patience", "min_delta",
                      "loss_config", "data_dir", "input_sha256")
    backbone_configs = [{key: value for key, value in config["model_config"].items() if key != "use_context"}
                        for config in (base_config, context_config)]
    if (backbone_configs[0] != backbone_configs[1]
            or any(base_config.get(key) != context_config.get(key) for key in matched_fields)):
        raise ValueError("Neural comparison configurations or prepared inputs differ beyond starting context")
    original = _neural(Path(reference).resolve(), "Attention: original features", False) if reference is not False else None
    linear = _read(root / "linear/metrics.json")
    memorization = _read(root / "memorization/metrics.json")
    if linear.get("test_evaluated") is not False or memorization.get("dev_or_test_read") is not False:
        raise ValueError("Follow-up comparisons must not evaluate test performance")
    if not math.isfinite(memorization["best_mse"]) or memorization["best_mse"] < 0:
        raise ValueError("Memorization result has invalid MSE")
    audits = {name: _read(root / "feature_audit" / name) for name in (
        "state_reconstruction.json", "normalization_math.json", "tensor_reconstruction.json")}
    if any(value.get("status") != "passed" for value in audits.values()):
        raise ValueError("Corrected profile, normalization and tensor audits must pass")
    baseline = {split: neural[0]["metrics"][split]["constant_baseline"] for split in ("train", "dev")}
    if baseline["dev"]["mse"] <= 0:
        raise ValueError("Relative MSE comparisons require a positive dev baseline")
    for split in ("train", "dev"):
        count, mse = baseline[split]["examples"], baseline[split]["mse"]
        for item in [*neural, *([original] if original else [])]:
            for kind in ("model", "constant_baseline"):
                if item["metrics"][split][kind]["examples"] != count:
                    raise ValueError("Comparison example counts differ")
            if not math.isclose(item["metrics"][split]["constant_baseline"]["mse"], mse, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError("Comparison constant-baseline MSE values differ")
        for label in ("players_only", "with_context"):
            value = linear["selected"][label][split]
            _metric_values(value)
            if value["examples"] != count or not math.isclose(value["constant_mse"], mse, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError("Linear comparison counts or constant-baseline MSE differ")
    rows = [_row("Constant: training mean", baseline["train"], baseline["dev"], baseline["dev"]["mse"],
                 source=root / "attention_players_only/metrics.json", corrected=False)]
    if original:
        rows.append(_row(original["label"], original["metrics"]["train"]["model"], original["metrics"]["dev"]["model"],
                         baseline["dev"]["mse"], source=original["directory"], corrected=False,
                         best_epoch=original["metrics"]["best_epoch"]))
    for name, label in (("players_only", "Ridge: players only"), ("with_context", "Ridge: starting context")):
        selected = linear["selected"][name]
        rows.append(_row(label, selected["train"], selected["dev"], baseline["dev"]["mse"],
                         source=root / "linear/metrics.json", corrected=True, penalty=selected["penalty"]))
    histories = []
    for item in neural:
        metrics = item["metrics"]
        rows.append(_row(item["label"], metrics["train"]["model"], metrics["dev"]["model"], baseline["dev"]["mse"],
                         source=item["directory"], corrected=True, best_epoch=metrics["best_epoch"]))
        history = _history(item["directory"] / "history.csv", ("epoch", "mse", "val_mse"))
        if (metrics["best_epoch"] not in [value + 1 for value in history["epoch"]]
                or not math.isclose(min(history["val_mse"]), metrics["dev"]["model"]["mse"], rel_tol=1e-5, abs_tol=1e-4)):
            raise ValueError("Saved selected checkpoint MSE/epoch disagrees with learning history")
        histories.append(history)
    # Read the final input before creating report artifacts, so incomplete runs
    # cannot leave a comparison that looks complete.
    _history(root / "memorization/history.csv", ("step", "mse"))
    _plots(root, rows, neural, memorization, histories)
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    input_paths = [root / "linear/metrics.json", root / "memorization/metrics.json"]
    input_paths += [item["directory"] / name for item in neural for name in ("metrics.json", "config.json", "history.csv")]
    if original:
        input_paths += [original["directory"] / "metrics.json", original["directory"] / "config.json"]
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    summary = dict(status="complete", cleaning_policy="profiles_v2", objective="point_difference",
                   selection_metric="unweighted dev MSE", test_evaluated=False,
                   train_examples=baseline["train"]["examples"], dev_examples=baseline["dev"]["examples"],
                   comparison=rows, best_dev_model=min(rows, key=lambda row: row["dev_mse"]),
                   best_corrected_model=min((row for row in rows if row["corrected_features"]), key=lambda row: row["dev_mse"]),
                   memorization=memorization, feature_audits={name: value["status"] for name, value in audits.items()},
                   original_reference=str(original["directory"]) if original else None,
                   old_artifacts_preserved=True, source_sha256=source_hashes,
                   neural_seeds=[item["config"].get("seed") for item in neural],
                   uncertainty="One seed per neural configuration; observed differences do not quantify variation across training seeds.",
                   memorization_scope="Optimization on a selected training subset only; not validation or generalization performance.",
                   starting_context="delta + a*m + b*m*t + c*delta*t, followed by home bias; m=start margin/20, t=elapsed minutes/48",
                   context_coefficients=neural[1]["metrics"].get("context_coefficients"))
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "train_examples", "dev_examples", "best_corrected_model")}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--original-reference", type=Path)
    parser.add_argument("--no-original-reference", action="store_true")
    args = parser.parse_args()
    report(args.root, False if args.no_original_reference else args.original_reference)


if __name__ == "__main__":
    main()
