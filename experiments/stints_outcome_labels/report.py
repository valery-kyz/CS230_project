"""Compare outcome-score objectives using a shared held-out scoring rule."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_outcome_labels_matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABEL_KINDS = ("soft", "outcome")
LABELS = {"soft": "Continuous soft labels", "outcome": "1 / 0.5 / 0 outcomes"}
COLORS = {"soft": "#2563eb", "outcome": "#d97706"}
PARTITIONS = ("train", "dev", "test")
METRIC_KEYS = ("examples", "outcome_bce", "score_mse", "bias", "non_tied_examples",
               "tied_examples", "non_tie_accuracy", "mean_score", "observed_mean_credit")


def _read(path):
    return json.loads(Path(path).read_text())


def _number(value, name, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} is outside its valid range")
    return float(value)


def _validate_metrics(values, name):
    for key in ("examples", "non_tied_examples", "tied_examples"):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "examples" else 0):
            raise ValueError(f"{name}.{key} must be a valid example count")
    if values["non_tied_examples"] + values["tied_examples"] != values["examples"]:
        raise ValueError(f"{name}: tie and non-tie counts must cover every example")
    for key in ("outcome_bce", "score_mse"):
        _number(values.get(key), f"{name}.{key}", minimum=0)
    for key in ("mean_score", "observed_mean_credit"):
        _number(values.get(key), f"{name}.{key}", minimum=0, maximum=1)
    _number(values.get("bias"), f"{name}.bias", minimum=-1, maximum=1)
    if values["non_tied_examples"]:
        _number(values.get("non_tie_accuracy"), f"{name}.non_tie_accuracy", minimum=0, maximum=1)
    elif values.get("non_tie_accuracy") is not None:
        raise ValueError(f"{name}: accuracy is undefined without non-tied examples")


def _policy_label(policy):
    if policy == "chronological":
        return "Historical"
    if policy in {"random_stint_once", "random_stint_once_subset"}:
        return "Shuffled stints"
    return policy


def _cohort_fingerprint(directory, partition, examples):
    """Validate identities/labels/exposure and compare cohorts independent of order."""
    path = directory / f"{partition}_predictions.npz"
    if not path.is_file():
        raise ValueError(f"Missing saved predictions needed for cohort validation: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"game_ids", "stint_ids", "points", "outcome", "minutes"}
        if not required <= set(archive.files):
            raise ValueError(f"{path}: missing cohort identities, points, exposure or outcome")
        games, stints = archive["game_ids"].astype(str), archive["stint_ids"].astype(str)
        points = np.asarray(archive["points"], np.float64)
        outcome = np.asarray(archive["outcome"], np.float64).reshape(-1)
        minutes = np.asarray(archive["minutes"], np.float64).reshape(-1)
    if games.shape != stints.shape or games.shape != (examples,) or points.shape != (examples, 2):
        raise ValueError(f"{path}: identities and scores disagree with metric counts")
    if outcome.shape != minutes.shape or outcome.shape != (examples,):
        raise ValueError(f"{path}: outcomes and exposure disagree with metric counts")
    if (not np.isfinite(points).all() or np.any(points < 0) or np.any(points != np.floor(points))
            or not np.isfinite(minutes).all() or np.any(minutes <= 0)):
        raise ValueError(f"{path}: invalid observed points or minutes")
    keys = list(zip(games.tolist(), stints.tolist()))
    if len(set(keys)) != examples or any(not g.strip() or not s.strip() for g, s in keys):
        raise ValueError(f"{path}: duplicate or empty stint identities")
    expected = np.where(points[:, 0] > points[:, 1], 1., np.where(points[:, 0] == points[:, 1], .5, 0.))
    if not np.array_equal(outcome, expected):
        raise ValueError(f"{path}: common outcome labels differ from observed point outcomes")
    order = np.lexsort((stints, games))
    digest = hashlib.sha256(json.dumps([keys[index] for index in order], separators=(",", ":")).encode())
    for values in (points[order], outcome[order], minutes[order]):
        digest.update(values.astype("<f8").tobytes())
    return digest.hexdigest()


def _discover(root):
    runs, matched, unique_runs = [], {}, set()
    for path in sorted(root.rglob("metrics.json")):
        directory = path.parent
        if not (directory / "config.json").is_file():
            continue
        config, metrics = _read(directory / "config.json"), _read(path)
        kind = config.get("label_kind")
        if kind not in LABEL_KINDS:
            continue
        policy = config.get("split_policy", metrics.get("split_policy"))
        seed = config.get("seed")
        if metrics.get("label_kind", kind) != kind or metrics.get("split_policy", policy) != policy:
            raise ValueError(f"{directory}: metric identities disagree with configuration")
        if config.get("checkpoint_metric", "val_outcome_bce") != "val_outcome_bce":
            raise ValueError(f"{directory}: comparisons require the common val_outcome_bce checkpoint metric")
        if not isinstance(config.get("initial_weight_sha256"), str):
            raise ValueError(f"{directory}: missing initial network weight hash")
        if "train" not in metrics or "dev" not in metrics:
            raise ValueError(f"{directory}: completed training and development metrics are required")
        group, identity = (policy, seed), (policy, seed, kind)
        if identity in unique_runs:
            raise ValueError(f"Duplicate completed run for {identity}")
        unique_runs.add(identity)
        for field in ("initial_weight_sha256", "split_manifest_id", "data_dir"):
            value = config.get(field)
            reference = matched.setdefault((group, field), value)
            if reference != value:
                raise ValueError(f"{group}: matched label runs disagree on {field}")
        for partition in PARTITIONS:
            if partition not in metrics:
                continue
            values = metrics[partition]
            _validate_metrics(values.get("metrics", {}), f"{directory}/{partition}")
            _validate_metrics(values.get("baseline", {}), f"{directory}/{partition}/baseline")
            reference = matched.setdefault((group, partition, "baseline"), values["baseline"])
            if reference != values["baseline"]:
                raise ValueError(f"{group}: {partition} baseline differs across label runs")
            fingerprint = _cohort_fingerprint(directory, partition, values["metrics"]["examples"])
            reference = matched.setdefault((group, partition, "cohort"), fingerprint)
            if reference != fingerprint:
                raise ValueError(f"{group}: {partition} cohort identities, labels or durations differ")
        runs.append(dict(directory=directory, name=str(directory.relative_to(root)), config=config,
                         metrics=metrics, kind=kind, policy=policy, seed=seed))
    if not runs:
        raise ValueError(f"No completed outcome-label runs found under {root}")
    runs.sort(key=lambda row: (row["policy"] != "chronological", str(row["policy"]),
                               str(row["seed"]), LABEL_KINDS.index(row["kind"])))
    return runs


def _winners(runs):
    groups = {}
    for row in runs:
        groups.setdefault((row["policy"], row["seed"]), []).append(row)
    return [min(rows, key=lambda row: (row["metrics"]["dev"]["metrics"]["outcome_bce"], row["name"]))
            for rows in groups.values()]


def _comparison_rows(runs):
    rows = []
    for run in runs:
        for partition in PARTITIONS:
            if partition not in run["metrics"]:
                continue
            for predictor, field in (("model", "metrics"), ("constant_training_credit", "baseline")):
                values = run["metrics"][partition][field]
                rows.append(dict(run=run["name"], split_policy=run["policy"], label_kind=run["kind"],
                                 seed=run["seed"], partition=partition, predictor=predictor,
                                 best_epoch=run["metrics"].get("best_epoch"),
                                 **{key: values[key] for key in METRIC_KEYS}))
    return rows


def _plot_learning(root, runs):
    policies = list(dict.fromkeys(row["policy"] for row in runs))
    figure, axes = plt.subplots(len(policies), 2, figsize=(12, 4 * len(policies)), squeeze=False)
    for row_index, policy in enumerate(policies):
        for run in (row for row in runs if row["policy"] == policy):
            path = run["directory"] / "history.csv"
            if not path.is_file():
                continue
            with path.open(newline="") as stream:
                history = list(csv.DictReader(stream))
            if not history:
                continue
            x = np.asarray([int(row["epoch"]) + 1 for row in history])
            label, color = LABELS[run["kind"]], COLORS[run["kind"]]
            for column, metric in ((0, "outcome_bce"), (1, "non_tie_accuracy")):
                for prefix, style, opacity in (("", "--", .5), ("val_", "-", 1.)):
                    key = prefix + metric
                    if key not in history[0]:
                        raise ValueError(f"{path}: missing common learning metric {key}")
                    values = np.asarray([float(row[key]) for row in history])
                    axes[row_index, column].plot(x, values * (100 if column else 1),
                                                 linestyle=style, alpha=opacity, color=color,
                                                 label=label if prefix else None)
            best_epoch = run["metrics"].get("best_epoch")
            best = next((row for row in history if int(row["epoch"]) + 1 == best_epoch), None)
            if best is not None:
                axes[row_index, 0].scatter(best_epoch, float(best["val_outcome_bce"]), color=color, s=30)
        for column, axis in enumerate(axes[row_index]):
            axis.set_title(f"{_policy_label(policy)}: " + ("common outcome BCE" if column == 0 else "non-tied direction accuracy"))
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Cross-entropy" if column == 0 else "Accuracy (%)")
            axis.grid(alpha=.2)
            if axis.lines:
                axis.legend(fontsize=8)
            else:
                axis.text(.5, .5, "history.csv unavailable", ha="center", transform=axis.transAxes)
    figure.suptitle("Common 1 / 0.5 / 0 evaluation; train dashed, dev solid", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "learning_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_calibration(root, runs):
    policies = list(dict.fromkeys(row["policy"] for row in runs))
    figure, axes = plt.subplots(len(policies), 2, figsize=(11, 4.4 * len(policies)), squeeze=False)
    for row_index, policy in enumerate(policies):
        for column, partition in enumerate(("dev", "test")):
            axis = axes[row_index, column]
            axis.plot([0, 1], [0, 1], color="#737373", linestyle="--", linewidth=1, label="Matched expected credit")
            found = False
            for run in (row for row in runs if row["policy"] == policy and partition in row["metrics"]):
                bins = run["metrics"][partition].get("calibration", [])
                bins = sorted((row for row in bins if row.get("count", 0) > 0),
                              key=lambda row: row["mean_prediction"])
                if not bins:
                    continue
                found = True
                x = [_number(row.get("mean_prediction"), "calibration prediction", minimum=0, maximum=1) for row in bins]
                y = [_number(row.get("observed_credit"), "calibration credit", minimum=0, maximum=1) for row in bins]
                axis.plot(x, y, marker="o", color=COLORS[run["kind"]], label=LABELS[run["kind"]])
            if not found:
                axis.text(.5, .4, f"{partition} calibration pending", ha="center", transform=axis.transAxes)
            axis.set_title(f"{_policy_label(policy)} / {partition}")
            axis.set_xlabel("Mean predicted outcome score")
            axis.set_ylabel("Observed mean credit (win=1, tie=0.5, loss=0)")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
    figure.suptitle("Outcome-score calibration; these scores are not outright win probabilities", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .95))
    path = root / "calibration.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def _markdown(runs, winners):
    lines = ["# Continuous soft labels versus 1 / 0.5 / 0 outcomes", "",
             "Both models output one sigmoid home outcome score. Selection uses **dev cross-entropy against the common 1 / 0.5 / 0 outcome labels**, excluding regularization. Raw training losses use different targets and do not rank the two objectives.", "",
             "## Dev-selected models", "",
             "| Split policy | Seed | Selected training labels | Dev outcome BCE | Best epoch |",
             "| --- | ---: | --- | ---: | ---: |"]
    for row in winners:
        lines.append(f"| {_policy_label(row['policy'])} | {row['seed']} | {LABELS[row['kind']]} | {row['metrics']['dev']['metrics']['outcome_bce']:.6f} | {row['metrics'].get('best_epoch', '—')} |")
    for partition in ("dev", "test", "train"):
        available = [row for row in runs if partition in row["metrics"]]
        if not available:
            continue
        lines += ["", f"## {partition.capitalize()} results", "",
                  "| Split policy | Training labels | Seed | N | Outcome BCE | Score MSE | Non-tied accuracy | Score bias |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        baseline_seen = set()
        for row in available:
            values = row["metrics"][partition]["metrics"]
            lines.append(f"| {_policy_label(row['policy'])} | {LABELS[row['kind']]} | {row['seed']} | {values['examples']:,} | {values['outcome_bce']:.6f} | {values['score_mse']:.6f} | {_percent(values['non_tie_accuracy'])} | {values['bias']:+.5f} |")
            group = row["policy"], row["seed"]
            if group not in baseline_seen:
                baseline_seen.add(group)
                values = row["metrics"][partition]["baseline"]
                lines.append(f"| {_policy_label(row['policy'])} | Constant training-credit baseline | {row['seed']} | {values['examples']:,} | {values['outcome_bce']:.6f} | {values['score_mse']:.6f} | {_percent(values['non_tie_accuracy'])} | {values['bias']:+.5f} |")
        lines += ["", "Actual ties are excluded from direction accuracy only; they remain in BCE, score MSE, and calibration. Predicted score 0.5 counts as incorrect on a non-tied outcome."]
        for group in dict.fromkeys((row["policy"], row["seed"]) for row in available):
            row = next(row for row in available if (row["policy"], row["seed"]) == group)
            values = row["metrics"][partition]["metrics"]
            lines.append(f"- {_policy_label(group[0])}, seed {group[1]}: {values['non_tied_examples']:,} non-tied and {values['tied_examples']:,} tied stints.")
        if len(available) < len(runs):
            lines += ["", f"{partition.capitalize()} is available for {len(available)} of {len(runs)} completed runs. Missing results are not inferred."]
    if not any("test" in row["metrics"] for row in runs):
        lines += ["", "Test evaluation is pending. No test results select a model or label family."]
    lines += ["", "## Protocol and interpretation", "",
              "- Continuous labels are sigmoid((H−A) / sqrt(1+H+A+t)), with actual stint minutes t and fixed coefficients a=b=c=1. Outcome labels are 1 for home win, 0.5 for tie, and 0 for home loss.",
              "- Both use binary cross-entropy, the same shared player encoder/identity embeddings, duration inputs, six seasons, a 60-second inclusive minimum, batch size 2,024, and initialization seed 42. Matched initial network hashes, baselines, stint identities, point labels, and durations are validated within each split policy.",
              "- The common target's expected value is P(home win) + 0.5 P(tie). Calibration compares mean prediction with observed mean half-credit outcome, not outright home-win frequency. A value of 0.5 does not identify the probability of a tie.",
              "- Soft labels are constructed advantage scores. Their apparent confidence is imposed by the fixed formula; this report evaluates them against actual common outcomes instead of accepting the formula as calibrated win probabilities.",
              "- The constant baseline is the mean training outcome credit and is shared by both label objectives.",
              "- Test results describe already-frozen checkpoints. Model and label-family selection use dev outcome BCE only.",
              "- Same-season final features make this retrospective analysis. Shuffled partitions can share games. One seed does not establish that small differences will repeat.",
              "", "## Artifacts", "",
              "- [Complete model and baseline metrics](comparison.csv)",
              "- [Common outcome learning curves](learning_curves.png)",
              "- [Outcome-score calibration](calibration.png)", ""]
    return "\n".join(lines)


def run(run_root):
    root = Path(run_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Run root does not exist: {root}")
    runs = _discover(root)
    rows, winners = _comparison_rows(runs), _winners(runs)
    comparison = root / "comparison.csv"
    with comparison.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves, calibration = _plot_learning(root, runs), _plot_calibration(root, runs)
    results = root / "RESULTS.md"
    results.write_text(_markdown(runs, winners))
    return dict(run_count=len(runs), test_evaluated_runs=sum("test" in row["metrics"] for row in runs),
                selection_metric="dev_outcome_bce", winners=[dict(split_policy=row["policy"], seed=row["seed"],
                    label_kind=row["kind"], run=row["name"], dev_outcome_bce=row["metrics"]["dev"]["metrics"]["outcome_bce"])
                    for row in winners], results=str(results), comparison=str(comparison),
                learning_curves=str(curves), calibration=str(calibration))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run_root), indent=2))


if __name__ == "__main__":
    main()
