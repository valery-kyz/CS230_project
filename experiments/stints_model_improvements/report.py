"""Aggregate three-seed improvement experiments and paired game-level effects.

All ranking uses development outcome cross-entropy. Test comparisons describe
frozen, dev-selected models, with game-cluster bootstrap uncertainty conditional
on the fitted seeds. The bootstrap averages losses/decisions, not predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_improvements_matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stints_outcome_labels.report import (
    _cohort_fingerprint, _policy_label, _validate_metrics)


STAGES = ("regularization", "context", "additive")
PARTITIONS = ("train", "dev", "test")
METRICS = ("outcome_bce", "non_tie_accuracy", "score_mse", "bias")
COLORS = dict(regularization="#2563eb", context="#7c3aed", additive="#d97706")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _discover(root):
    rows, unique, references, initialization = [], set(), {}, {}
    for path in sorted(root.rglob("metrics.json")):
        directory = path.parent
        if not (directory / "config.json").is_file():
            continue
        config, metrics = _read(directory / "config.json"), _read(path)
        experiment, stage = config.get("experiment_name"), config.get("stage")
        if not isinstance(experiment, str) or not experiment or stage not in STAGES:
            continue
        policy = config.get("split_policy", metrics.get("split_policy"))
        seed = config.get("seed")
        _require(policy in {"chronological", "random_stint_once", "random_stint_once_subset"},
                 f"{directory}: unknown split policy")
        _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
                 f"{directory}: seed must be a nonnegative integer")
        _require(config.get("checkpoint_metric", "val_outcome_bce") == "val_outcome_bce",
                 f"{directory}: require the common dev outcome BCE checkpoint metric")
        _require("train" in metrics and "dev" in metrics, f"{directory}: incomplete fitting metrics")
        key = policy, experiment, seed
        _require(key not in unique, f"Duplicate completed run {key}")
        unique.add(key)
        for field in ("data_dir", "split_manifest_id"):
            value = config.get(field)
            reference = references.setdefault((policy, field), value)
            _require(reference == value, f"{policy}: data/split provenance differs across runs")
        # Only identically shaped MLP regularization variants must share initial
        # weights. Context and additive heads deliberately have different shapes.
        if stage == "regularization" and config.get("variant", "mlp") == "mlp":
            weight_hash = config.get("initial_weight_sha256", config.get("matched_initialhash"))
            _require(isinstance(weight_hash, str), f"{directory}: missing matched initialization hash")
            reference = initialization.setdefault((policy, seed), weight_hash)
            _require(reference == weight_hash, f"{policy}/{seed}: regularization initializations differ")
        for partition in PARTITIONS:
            if partition not in metrics:
                continue
            result = metrics[partition]
            _validate_metrics(result.get("metrics", {}), f"{directory}/{partition}")
            _validate_metrics(result.get("baseline", {}), f"{directory}/{partition}/baseline")
            baseline = references.setdefault((policy, partition, "baseline"), result["baseline"])
            _require(baseline == result["baseline"], f"{policy}: {partition} baseline differs")
            if partition in {"dev", "test"}:
                fingerprint = _cohort_fingerprint(directory, partition, result["metrics"]["examples"])
                reference = references.setdefault((policy, partition, "cohort"), fingerprint)
                _require(reference == fingerprint, f"{policy}: {partition} cohort identities or labels differ")
        diagnostics = (_read(directory / "embedding_diagnostics.json")
                       if (directory / "embedding_diagnostics.json").is_file() else None)
        rows.append(dict(directory=directory, name=str(directory.relative_to(root)), config=config,
                         metrics=metrics, experiment=experiment, stage=stage, policy=policy, seed=seed,
                         diagnostics=diagnostics))
    _require(bool(rows), f"No completed improvement runs under {root}")
    return sorted(rows, key=lambda row: (row["policy"] != "chronological", row["policy"],
        STAGES.index(row["stage"]), row["experiment"] != "baseline", row["experiment"], row["seed"]))


def _aggregate(runs, expected_seeds):
    groups = {}
    for row in runs:
        groups.setdefault((row["policy"], row["experiment"]), []).append(row)
    result = []
    for (policy, experiment), rows in groups.items():
        _require(len({row["stage"] for row in rows}) == 1, f"{experiment}: stage differs across seeds")
        seeds = sorted(row["seed"] for row in rows)
        group = dict(split_policy=policy, experiment_name=experiment, stage=rows[0]["stage"],
                     seeds=seeds, seed_count=len(seeds), complete=seeds == list(expected_seeds),
                     partition_seed_counts={})
        parents = {row["config"].get("parent_experiment") for row in rows}
        _require(len(parents) == 1, f"{experiment}: selected parent differs across seeds")
        group["parent_experiment"] = next(iter(parents))
        diagnostics = [row["diagnostics"] for row in rows if row["diagnostics"] is not None]
        group["embedding_diagnostics"] = None
        if diagnostics:
            def mean_field(field):
                values = [row[field] for row in diagnostics if row.get(field) is not None]
                return float(np.mean(values)) if values else None
            masking_deltas = []
            shuffle_deltas = []
            for record in diagnostics:
                before = record.get("original_dev", {})
                before = before.get("metrics", before)
                masked = record.get("masked_dev", {})
                masked = masked.get("metrics", masked)
                if "outcome_bce" in before and "outcome_bce" in masked:
                    masking_deltas.append(masked["outcome_bce"] - before["outcome_bce"])
                for shuffled in record.get("shuffled_dev", []):
                    values = shuffled.get("metrics", shuffled)
                    if "outcome_bce" in before and "outcome_bce" in values:
                        shuffle_deltas.append(values["outcome_bce"] - before["outcome_bce"])
            group["embedding_diagnostics"] = dict(
                seeds_available=len(diagnostics), median_norm_mean=mean_field("median_norm"),
                initial_median_norm_mean=mean_field("initial_median_norm"),
                median_displacement_mean=mean_field("median_displacement"),
                masked_dev_bce_delta_mean=float(np.mean(masking_deltas)) if masking_deltas else None,
                shuffled_dev_bce_delta_mean=float(np.mean(shuffle_deltas)) if shuffle_deltas else None)
        for partition in PARTITIONS:
            values = [row["metrics"][partition]["metrics"] for row in rows if partition in row["metrics"]]
            group["partition_seed_counts"][partition] = len(values)
            for metric in METRICS:
                observed = [value[metric] for value in values if value[metric] is not None]
                group[f"{partition}_{metric}_mean"] = float(np.mean(observed)) if observed else None
                group[f"{partition}_{metric}_std"] = float(np.std(observed, ddof=1)) if len(observed) > 1 else 0. if observed else None
        result.append(group)
    return result


def _winners(groups):
    eligible = [group for group in groups if group["complete"]]
    global_winners, stage_winners = [], []
    for policy in dict.fromkeys(group["split_policy"] for group in eligible):
        rows = [group for group in eligible if group["split_policy"] == policy]
        choose = lambda candidates: min(candidates, key=lambda group: (group["dev_outcome_bce_mean"], group["experiment_name"]))
        global_winners.append(choose(rows))
        for stage in STAGES:
            candidates = [group for group in rows if group["stage"] == stage]
            if candidates:
                stage_winners.append(choose(candidates))
    return global_winners, stage_winners


def load_predictions(directory, partition="test"):
    path = Path(directory) / f"{partition}_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        needed = {"score", "points", "outcome", "minutes", "game_ids", "stint_ids"}
        _require(needed <= set(archive.files), f"{path}: missing prediction fields")
        values = {name: archive[name] for name in needed}
    points = np.asarray(values["points"], np.float64)
    score = np.asarray(values["score"], np.float64).reshape(-1)
    outcome = np.asarray(values["outcome"], np.float64).reshape(-1)
    minutes = np.asarray(values["minutes"], np.float64).reshape(-1)
    games, stints = values["game_ids"].astype(str), values["stint_ids"].astype(str)
    count = len(score)
    _require(count > 0 and points.shape == (count, 2) and games.shape == stints.shape == (count,)
             and outcome.shape == minutes.shape == (count,), f"{path}: misaligned prediction arrays")
    _require(np.isfinite(score).all() and np.all((score >= 0) & (score <= 1))
             and np.isfinite(points).all() and np.all(points >= 0) and np.all(points == np.floor(points))
             and np.isfinite(minutes).all() and np.all(minutes > 0), f"{path}: invalid prediction arrays")
    expected = np.where(points[:, 0] > points[:, 1], 1., np.where(points[:, 0] == points[:, 1], .5, 0.))
    _require(np.array_equal(expected, outcome), f"{path}: outcome labels disagree with points")
    keys = list(zip(games.tolist(), stints.tolist()))
    _require(len(set(keys)) == count and all(game.strip() and stint.strip() for game, stint in keys),
             f"{path}: duplicate or empty identities")
    order = np.lexsort((stints, games))
    return dict(keys=[keys[index] for index in order], games=games[order], score=score[order],
                points=points[order], outcome=outcome[order], minutes=minutes[order])


def _aligned(reference, candidate, allow_duration_rounding=False):
    _require(reference["keys"] == candidate["keys"], "Paired prediction identities differ")
    for field in ("points", "outcome"):
        _require(np.array_equal(reference[field], candidate[field]), f"Paired {field} differ")
    before, after = reference["minutes"], candidate["minutes"]
    if np.array_equal(before, after):
        return
    if allow_duration_rounding:
        # Prepared datasets have used both (float32(seconds) / float32(60))
        # and float32(float64(seconds) / 60). Permit only adjacent float32
        # representations, rather than a loose relative or absolute tolerance.
        before32, after32 = np.asarray(before, np.float32), np.asarray(after, np.float32)
        exact_float32 = (np.array_equal(before, before32) and np.array_equal(after, after32))
        if exact_float32 and before32.shape == after32.shape and np.all(before32 > 0) and np.all(after32 > 0):
            steps = np.abs(before32.view(np.uint32).astype(np.int64)
                           - after32.view(np.uint32).astype(np.int64))
            if np.all(steps <= 1):
                return
    _require(False, "Paired minutes differ")


def _bce(outcome, score):
    score = np.clip(score, 1e-7, 1 - 1e-7)
    return -outcome * np.log(score) - (1 - outcome) * np.log1p(-score)


def paired_game_bootstrap(reference_runs, candidate_runs, repeats=1000, seed=123,
                          allow_duration_rounding=False):
    """Candidate minus reference effects, clustered by game and paired by seed.

    Per-stint losses and correctness are averaged over fitted seeds first. The
    bootstrap resamples games, preserving every stint belonging to each sampled
    game. It does not average scores into an ensemble. Its intervals condition
    on the fitted seeds and exclude training/selection uncertainty. Duration
    pairing is exact by default; an explicit opt-in permits at most one float32
    ULP to accommodate two equivalent seconds-to-minutes rounding conventions.
    """
    _require(isinstance(repeats, int) and not isinstance(repeats, bool) and repeats > 0,
             "Bootstrap repeats must be a positive integer")
    _require(set(reference_runs) == set(candidate_runs) and bool(reference_runs), "Paired seeds differ")
    loss_deltas, correct_deltas, per_seed = [], [], []
    reference = None
    for fitted_seed in sorted(reference_runs):
        before = load_predictions(reference_runs[fitted_seed])
        after = load_predictions(candidate_runs[fitted_seed])
        _aligned(before, after, allow_duration_rounding=allow_duration_rounding)
        if reference is None:
            reference = before
        else:
            _aligned(reference, before, allow_duration_rounding=allow_duration_rounding)
        outcome = before["outcome"]
        loss_delta = _bce(outcome, after["score"]) - _bce(outcome, before["score"])
        non_tied = outcome != .5
        correct_before = np.sign(before["score"] - .5) == np.sign(outcome - .5)
        correct_after = np.sign(after["score"] - .5) == np.sign(outcome - .5)
        correct_delta = correct_after.astype(float) - correct_before.astype(float)
        correct_delta[~non_tied] = 0.
        loss_deltas.append(loss_delta)
        correct_deltas.append(correct_delta)
        per_seed.append(dict(seed=fitted_seed, outcome_bce_delta=float(loss_delta.mean()),
            non_tie_accuracy_delta=float(correct_delta[non_tied].mean()) if non_tied.any() else None))
    games, inverse = np.unique(reference["games"], return_inverse=True)
    loss_delta = np.mean(loss_deltas, axis=0)
    correct_delta = np.mean(correct_deltas, axis=0)
    non_tied = reference["outcome"] != .5
    counts = np.bincount(inverse).astype(float)
    non_counts = np.bincount(inverse, weights=non_tied).astype(float)
    loss_sum = np.bincount(inverse, weights=loss_delta)
    correct_sum = np.bincount(inverse, weights=correct_delta)
    random = np.random.default_rng(seed)
    loss_samples, accuracy_samples = [], []
    for start in range(0, repeats, 100):
        multiplicity = random.multinomial(len(games), np.full(len(games), 1. / len(games)),
                                         size=min(100, repeats - start))
        loss_samples.extend((multiplicity @ loss_sum / (multiplicity @ counts)).tolist())
        denominators = multiplicity @ non_counts
        valid = denominators > 0
        accuracy_samples.extend((multiplicity[valid] @ correct_sum / denominators[valid]).tolist())

    def interval(point, samples):
        return dict(delta=point, ci95=np.quantile(samples, [.025, .975]).tolist(),
                    valid_replicates=len(samples)) if samples else None

    return dict(examples=len(loss_delta), non_tied_examples=int(non_tied.sum()), games=len(games),
        seeds=sorted(reference_runs), repeats=repeats, bootstrap_seed=seed,
        delta_definition="candidate minus baseline; negative BCE and positive accuracy are better",
        averaging="mean per-stint loss/correctness over fitted seeds; not an ensemble",
        uncertainty_scope="game resampling conditional on fitted seeds; excludes model-selection/training uncertainty",
        outcome_bce=interval(float(loss_delta.mean()), loss_samples),
        non_tie_accuracy=interval(float(correct_delta[non_tied].mean()) if non_tied.any() else None, accuracy_samples),
        per_seed=per_seed)


def _paired_comparisons(runs, stage_winners, repeats):
    index = {(row["policy"], row["experiment"], row["seed"]): row for row in runs}
    comparisons, planned = [], {}
    for winner in stage_winners:
        key = winner["split_policy"], "baseline", winner["experiment_name"]
        planned[key] = dict(split_policy=winner["split_policy"], stage=winner["stage"],
            experiment_name=winner["experiment_name"], baseline="baseline", seeds=winner["seeds"],
            selection="lowest mean dev outcome BCE within stage")
    groups = {}
    for row in runs:
        groups.setdefault((row["policy"], row["experiment"]), []).append(row)
    for (policy, experiment), rows in groups.items():
        parent = rows[0]["config"].get("parent_experiment")
        if experiment == "additive_context":
            parent = "additive"
        if parent and experiment in {"context_embeddings", "context_no_identity", "additive_context"}:
            key = policy, parent, experiment
            planned.setdefault(key, dict(split_policy=policy, stage=rows[0]["stage"],
                experiment_name=experiment, baseline=parent, seeds=sorted(row["seed"] for row in rows),
                selection="predeclared nested context comparison; embedding parent chosen on dev only"))
    for record in planned.values():
        policy, experiment, seeds = record["split_policy"], record["experiment_name"], record["seeds"]
        reference = [index.get((policy, record["baseline"], seed)) for seed in seeds]
        candidate = [index[(policy, experiment, seed)] for seed in seeds]
        if any(row is None or "test" not in row["metrics"] for row in reference + candidate):
            record["status"] = "pending matching baseline/test evaluations"
        else:
            record["status"] = "complete"
            record["paired_test"] = paired_game_bootstrap(
                {row["seed"]: row["directory"] for row in reference},
                {row["seed"]: row["directory"] for row in candidate}, repeats=repeats)
        comparisons.append(record)
    return comparisons


def _plot(root, groups, runs):
    policies = list(dict.fromkeys(row["split_policy"] for row in groups))
    figure, axes = plt.subplots(len(policies), 3, figsize=(19, 4.8 * len(policies)), squeeze=False)
    for index, policy in enumerate(policies):
        selected = [row for row in groups if row["split_policy"] == policy]
        x = np.arange(len(selected))
        for column, (partition, metric, title, scale) in enumerate((
            ("dev", "outcome_bce", "Dev outcome BCE", 1.),
            ("test", "outcome_bce", "Frozen test outcome BCE", 1.),
            ("test", "non_tie_accuracy", "Frozen test non-tied accuracy", 100.))):
            axis = axes[index, column]
            found = False
            for position, group in enumerate(selected):
                mean = group[f"{partition}_{metric}_mean"]
                if mean is None:
                    continue
                found = True
                std = group[f"{partition}_{metric}_std"]
                color = COLORS[group["stage"]]
                axis.errorbar(position, mean * scale, yerr=std * scale, fmt="o", color=color, capsize=3)
                values = [row["metrics"][partition]["metrics"][metric] * scale for row in runs
                          if row["policy"] == policy and row["experiment"] == group["experiment_name"]
                          and partition in row["metrics"] and row["metrics"][partition]["metrics"][metric] is not None]
                offsets = np.linspace(-.1, .1, len(values))
                axis.scatter(position + offsets, values, s=13, color=color, alpha=.45)
            axis.set_title(f"{_policy_label(policy)}\n{title}", fontsize=10)
            axis.set_xticks(x, [row["experiment_name"].replace("_", " ") for row in selected], rotation=45, ha="right", fontsize=8)
            axis.set_ylabel("Cross-entropy" if metric == "outcome_bce" else "Accuracy (%)")
            axis.grid(axis="y", alpha=.2)
            if not found:
                axis.text(.5, .5, "Test evaluation pending", transform=axis.transAxes, ha="center")
    figure.suptitle("Three-seed means ± sample SD; small dots are individual fitted seeds", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "overview.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _formatted(value, std=None, *, percent=False):
    if value is None:
        return "—"
    if percent:
        return f"{value * 100:.2f}%" + (f" ± {std * 100:.2f} pp" if std is not None else "")
    return f"{value:.6f}" + (f" ± {std:.6f}" if std is not None else "")


def _markdown(groups, global_winners, stage_winners, comparisons, expected_seeds, run_count):
    lines = ["# Stint model improvement study", "",
        "This study tests embedding regularization, pre-stint context, and player-additive baselines. All models predict expected home outcome credit: **1 for home outscoring away, 0.5 for a tie, 0 for home being outscored**. Scores are not literal outright-win probabilities.", "",
        f"Seeds: {', '.join(map(str, expected_seeds))}. Completed fits: {run_count}. Selection uses **mean dev outcome BCE across all required seeds**, never test accuracy or test loss. Error bars and ± values below are sample standard deviations across fitted seeds, not confidence intervals.", "",
        "## Dev-selected models", "",
        "| Split policy | Scope | Selected experiment | Mean dev BCE | Seeds |",
        "| --- | --- | --- | ---: | --- |"]
    for scope, winners in (("overall", global_winners), ("stage", stage_winners)):
        for row in winners:
            label = "overall" if scope == "overall" else row["stage"]
            lines.append(f"| {_policy_label(row['split_policy'])} | {label} | {row['experiment_name']} | {row['dev_outcome_bce_mean']:.6f} | {', '.join(map(str, row['seeds']))} |")
    if not global_winners:
        lines += ["", "No group yet covers every required seed; selection is pending."]
    for partition in ("dev", "test"):
        lines += ["", f"## {partition.capitalize()} results", "",
            "| Split policy | Stage | Experiment | Seeds available | Outcome BCE | Non-tied accuracy | Score MSE |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for row in groups:
            lines.append(f"| {_policy_label(row['split_policy'])} | {row['stage']} | {row['experiment_name']} | {row['partition_seed_counts'][partition]}/{len(expected_seeds)} | {_formatted(row[f'{partition}_outcome_bce_mean'], row[f'{partition}_outcome_bce_std'])} | {_formatted(row[f'{partition}_non_tie_accuracy_mean'], row[f'{partition}_non_tie_accuracy_std'], percent=True)} | {_formatted(row[f'{partition}_score_mse_mean'], row[f'{partition}_score_mse_std'])} |")
        if any(row["partition_seed_counts"][partition] < len(expected_seeds) for row in groups):
            lines += ["", f"{partition.capitalize()} coverage is incomplete for some groups. Partial means are descriptive and do not qualify an experiment for dev selection without all required seeds."]
    lines += ["", "## Paired frozen-test comparisons", "",
        "Stage-winner rows were selected by mean dev BCE before these comparisons; additional parent-to-context comparisons are predeclared. Predictions are paired on identical game/stint identities and labels. Effects average each fitted seed's per-stint loss/correctness; these are **not ensemble predictions**. Negative BCE deltas and positive accuracy deltas favor the candidate.", "",
        "| Split policy | Reference → candidate | Δ BCE [95% interval] | Δ accuracy [95% interval], pp | Games |",
        "| --- | --- | ---: | ---: | ---: |"]
    for row in comparisons:
        if row["status"] != "complete":
            lines.append(f"| {_policy_label(row['split_policy'])} | {row['baseline']} → {row['experiment_name']} | Pending | Pending | — |")
            continue
        effect = row["paired_test"]
        bce, accuracy = effect["outcome_bce"], effect["non_tie_accuracy"]
        bce_text = f"{bce['delta']:+.6f} [{bce['ci95'][0]:+.6f}, {bce['ci95'][1]:+.6f}]"
        accuracy_text = (f"{accuracy['delta'] * 100:+.3f} [{accuracy['ci95'][0] * 100:+.3f}, {accuracy['ci95'][1] * 100:+.3f}]"
                         if accuracy else "Undefined: no non-ties")
        lines.append(f"| {_policy_label(row['split_policy'])} | {row['baseline']} → {row['experiment_name']} | {bce_text} | {accuracy_text} | {effect['games']} |")
    lines += ["", "Nested context rows compare against the corresponding selected embedding parent, the no-identity parent, or the additive model. They separate adding context from changing the regularization setting."]
    diagnostics = [row for row in groups if row.get("embedding_diagnostics") is not None]
    if diagnostics:
        lines += ["", "## Identity-vector diagnostics on dev", "",
            "Mean across fitted seeds; masking/shuffling are frozen-model diagnostics. They do not replace the retrained no-identity comparison.", "",
            "| Split policy | Experiment | Median norm | Initial median norm | Median displacement | Masked Δ BCE | Shuffled Δ BCE |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in diagnostics:
            diag = row["embedding_diagnostics"]
            lines.append(f"| {_policy_label(row['split_policy'])} | {row['experiment_name']} | {_formatted(diag['median_norm_mean'])} | {_formatted(diag['initial_median_norm_mean'])} | {_formatted(diag['median_displacement_mean'])} | {_formatted(diag['masked_dev_bce_delta_mean'])} | {_formatted(diag['shuffled_dev_bce_delta_mean'])} |")
    lines += ["", "Intervals resample whole games with replacement, retaining all their stints. They condition on these fitted seeds and do not cover training randomness beyond the observed seed spread, hyperparameter search, or model-selection uncertainty. The intervals are exploratory and are not adjusted for multiple comparisons.", "",
        "## Interpretation and controls", "",
        "- The six-season, inclusive ≥60-second cohort and parent split membership are retained. Minibatch size is 2,024; targets are the common 1/0.5/0 outcomes.",
        "- Regularization variants use matched MLP initialization within each seed. Permanently disabling identities during training is a retrained ablation, unlike the earlier frozen-model masking diagnostic.",
        "- Stored identity vectors in the no-identity control are unused by construction. Their remaining magnitude is not evidence of learned identity signal; scalar additive coefficients likewise are not directly comparable to eight-dimensional vector norms.",
        "- Context features describe the state at the start of a stint. No realized stint points or ending score enter prediction. Context-only models show how much context can explain independently of lineups.",
        "- Context embedding choices, when selected from the regularization stage, are selected using dev only. Their metadata remains in each run configuration. Additive baselines estimate association, not causal player ability.",
        "- Additive models use zero initialization and fixed training order without stochastic layers. Their repeated seeds are deterministic controls; zero seed SD does not establish robustness to a range of initializations.",
        "- Non-tied accuracy excludes actual ties; ties remain in cross-entropy, squared error and calibration. A neutral prediction is incorrect on a non-tied outcome.",
        "- Same-season final player statistics make this retrospective analysis. A shuffled partition can share games across boundaries. Game-cluster intervals address within-test-game dependence, not train/test game sharing.",
        "- Source models and previous experiment artifacts remain separate. Small gains should be assessed against both seed spread and paired game-level uncertainty.", "",
        "[Overview plot](overview.png) · [Grouped metrics](comparison.csv) · [Paired effects](CI.json)", ""]
    return "\n".join(lines)


def run(run_root, bootstrap_repeats=1000, expected_seeds=(42, 43, 44)):
    root = Path(run_root).resolve()
    _require(root.is_dir(), f"Report root does not exist: {root}")
    expected_seeds = tuple(sorted(expected_seeds))
    _require(bool(expected_seeds) and len(set(expected_seeds)) == len(expected_seeds), "Expected seeds must be unique")
    runs = _discover(root)
    groups = _aggregate(runs, expected_seeds)
    global_winners, stage_winners = _winners(groups)
    comparisons = _paired_comparisons(runs, stage_winners, bootstrap_repeats)
    comparison_path = root / "comparison.csv"
    diagnostic_fields = ("seeds_available", "median_norm_mean", "initial_median_norm_mean",
                         "median_displacement_mean", "masked_dev_bce_delta_mean", "shuffled_dev_bce_delta_mean")
    flat = [{key: value for key, value in group.items() if key not in {"partition_seed_counts", "embedding_diagnostics", "seeds"}} |
            dict(seeds=",".join(map(str, group["seeds"]))) |
            {f"{partition}_seed_count": group["partition_seed_counts"][partition] for partition in PARTITIONS} |
            {f"embedding_{key}": (group["embedding_diagnostics"] or {}).get(key) for key in diagnostic_fields}
            for group in groups]
    with comparison_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    plot = _plot(root, groups, runs)
    summary = dict(run_count=len(runs), expected_seeds=list(expected_seeds),
        test_evaluated_runs=sum("test" in row["metrics"] for row in runs),
        selection_metric="mean_dev_outcome_bce", groups=groups, winners=global_winners,
        stage_winners=stage_winners, comparisons=comparisons)
    _write(root / "CI.json", summary)
    results = root / "RESULTS.md"
    results.write_text(_markdown(groups, global_winners, stage_winners, comparisons, expected_seeds, len(runs)))
    return dict(run_count=len(runs), test_evaluated_runs=summary["test_evaluated_runs"],
        selection_metric=summary["selection_metric"], winners=global_winners,
        stage_winners=stage_winners, results=str(results), comparison=str(comparison_path),
        confidence_intervals=str(root / "CI.json"), overview=str(plot))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.run_root, args.bootstrap_repeats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
