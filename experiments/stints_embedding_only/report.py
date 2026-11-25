"""Compare embedding-only models with matched, previously frozen references.

All selections use mean development outcome BCE across the declared seeds.
Test scores are descriptive, with paired game-cluster intervals conditional on
the fitted models. No synthetic probability labels or fixed player statistics
enter the new models.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_embedding_only_mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stints_model_improvements import report as shared


REPO = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = REPO / "experiments/stints_model_improvements/outputs/three_steps_min60"
VARIANTS = ("embedding_only", "embedding_context")
EXPERIMENTS = ("embeddings", "embeddings_no_l2", "embeddings_context", "embeddings_context_no_l2")
REFERENCE_NAMES = ("baseline", "context_no_identity", "context_embeddings", "additive", "additive_context")
PARTITIONS = ("train", "dev", "test")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _context(row):
    return row["config"]["variant"] == "embedding_context"


def _discover(root):
    runs = shared._discover(root)
    initializations = {}
    for row in runs:
        config = row["config"]
        _require(config.get("variant") in VARIANTS and row["experiment"] in EXPERIMENTS,
                 f"{row['directory']}: unexpected embedding-only variant")
        _require(_context(row) == row["experiment"].startswith("embeddings_context"),
                 f"{row['directory']}: experiment name and context inputs disagree")
        _require(config.get("uses_fixed_player_statistics") is False,
                 f"{row['directory']}: explicitly declare that fixed player statistics are excluded")
        _require(config.get("feature_timing") == "not_applicable_no_player_statistics",
                 f"{row['directory']}: player-statistics feature timing must be inapplicable")
        model_config = config.get("model_config", {})
        _require(model_config.get("feature_count", 0) in (0, None),
                 f"{row['directory']}: fixed feature_count must be absent or zero")
        expected = {"home_ids", "away_ids", "minutes"} | ({"context"} if _context(row) else set())
        inputs = config.get("model_input_names")
        _require(isinstance(inputs, list) and len(inputs) == len(expected) and set(inputs) == expected,
                 f"{row['directory']}: model_input_names must contain only IDs, duration and optional context")
        _require(config.get("identity_disabled", False) is False,
                 f"{row['directory']}: embedding-only model must learn and use its identity path")
        _require(config.get("checkpoint_metric") == "val_outcome_bce",
                 f"{row['directory']}: require common outcome BCE checkpoint selection")
        key = row["policy"], row["seed"], config["variant"]
        weight_hash = config.get("initial_weight_sha256")
        _require(isinstance(weight_hash, str) and bool(weight_hash), f"{row['directory']}: missing initial hash")
        reference = initializations.setdefault(key, weight_hash)
        _require(reference == weight_hash, f"{key}: L2 variants must share initial weights")
    return runs


def _choose(groups, runs):
    index = {(row["policy"], row["experiment"]): _context(row) for row in runs}
    winners, context_winners = [], []
    for policy in dict.fromkeys(group["split_policy"] for group in groups):
        eligible = [group for group in groups if group["split_policy"] == policy and group["complete"]]
        choose = lambda rows: min(rows, key=lambda row: (row["dev_outcome_bce_mean"], row["experiment_name"]))
        if eligible:
            winners.append(choose(eligible))
        for context in (False, True):
            selected = [group for group in eligible if index[(policy, group["experiment_name"])] == context]
            if selected:
                context_winners.append(dict(use_context=context, **choose(selected)))
    return winners, context_winners


def _references(root):
    if root is None:
        return []
    root = Path(root).resolve()
    _require(root.is_dir(), f"Reference study root does not exist: {root}")
    return [row for row in shared._discover(root) if row["experiment"] in REFERENCE_NAMES]


def _reference_comparisons(runs, references, winners, context_winners, repeats):
    index = {(row["policy"], row["experiment"], row["seed"]): row for row in runs}
    reference_index = {(row["policy"], row["experiment"], row["seed"]): row for row in references}
    plans = {}
    for winner in context_winners:
        names = (("context_no_identity", "context_embeddings", "additive_context") if winner["use_context"]
                 else ("baseline", "additive"))
        for name in names:
            plans[(winner["split_policy"], name, winner["experiment_name"])] = dict(
                split_policy=winner["split_policy"], reference=name, candidate=winner["experiment_name"],
                seeds=winner["seeds"], selection="lowest mean dev BCE within the declared context condition")
    # A direct benchmark against the previous dev-selected statistics+context
    # model is useful even if a no-context embedding-only model wins here. It is
    # marked as an overall benchmark, not as an isolated context ablation.
    for winner in winners:
        plans.setdefault((winner["split_policy"], "context_no_identity", winner["experiment_name"]), dict(
            split_policy=winner["split_policy"], reference="context_no_identity", candidate=winner["experiment_name"],
            seeds=winner["seeds"], selection="new overall dev winner versus prior dev-selected benchmark; inputs may differ"))
    results = []
    for record in plans.values():
        policy, name, candidate = record["split_policy"], record["reference"], record["candidate"]
        before = [reference_index.get((policy, name, seed)) for seed in record["seeds"]]
        after = [index[(policy, candidate, seed)] for seed in record["seeds"]]
        if any(row is None for row in before):
            results.append(record | dict(status="pending matching reference seeds"))
            continue
        # Validate the development population even when tests are deferred.
        for old, new in zip(before, after):
            shared._aligned(shared.load_predictions(old["directory"], "dev"),
                            shared.load_predictions(new["directory"], "dev"), allow_duration_rounding=True)
        if any("test" not in row["metrics"] for row in before + after):
            results.append(record | dict(status="pending frozen test evaluations"))
            continue
        effects = shared.paired_game_bootstrap(
            {row["seed"]: row["directory"] for row in before},
            {row["seed"]: row["directory"] for row in after}, repeats=repeats,
            allow_duration_rounding=True)
        results.append(record | dict(status="complete", paired_test=effects))
    return results


def _oov_summary(runs, winners):
    """Describe test coverage of dev-selected models without changing selection."""
    selected = {(row["split_policy"], row["experiment_name"]) for row in winners}
    result = []
    for policy, experiment in sorted(selected):
        rows = [row for row in runs if (row["policy"], row["experiment"]) == (policy, experiment)
                and "test" in row["metrics"]]
        for name in ("all_players_seen", "contains_unseen_player"):
            values = [row["metrics"]["test"].get("oov_breakdown", {}).get(name) for row in rows]
            values = [value for value in values if value is not None]
            if not values:
                continue
            counts = {value["examples"] for value in values}
            _require(len(counts) == 1, f"{policy}/{experiment}: OOV cohort counts differ across seeds")
            count = next(iter(counts))
            total = rows[0]["metrics"]["test"]["metrics"]["examples"]
            record = dict(split_policy=policy, experiment_name=experiment, subset=name,
                seeds_available=len(values), examples=count, fraction=count / total,
                non_tied_examples=values[0].get("non_tied_examples", 0),
                too_small_for_comparison=0 < count < 30)
            for metric in ("outcome_bce", "non_tie_accuracy"):
                observations = [value[metric] for value in values if value.get(metric) is not None]
                record[f"{metric}_mean"] = float(np.mean(observations)) if observations else None
                record[f"{metric}_std"] = (float(np.std(observations, ddof=1)) if len(observations) > 1
                                           else 0. if observations else None)
            result.append(record)
    return result


def _fmt(value, std=None, percent=False):
    if value is None:
        return "—"
    if percent:
        text = f"{100*value:.2f}%"
        return text + (f" ± {100*std:.2f} pp" if std is not None else "")
    text = f"{value:.6f}"
    return text + (f" ± {std:.6f}" if std is not None else "")


def _plot(root, groups, reference_groups):
    policies = list(dict.fromkeys(group["split_policy"] for group in groups))
    figure, axes = plt.subplots(len(policies), 3, figsize=(20, 4.8 * len(policies)), squeeze=False)
    for row_index, policy in enumerate(policies):
        selected = [("new", group) for group in groups if group["split_policy"] == policy]
        selected += [("reference", group) for group in reference_groups if group["split_policy"] == policy]
        for column, (partition, metric, multiplier, title) in enumerate((
            ("dev", "outcome_bce", 1., "Dev common outcome BCE"),
            ("test", "outcome_bce", 1., "Frozen test outcome BCE"),
            ("test", "non_tie_accuracy", 100., "Frozen test non-tied accuracy"))):
            axis = axes[row_index, column]
            for position, (kind, group) in enumerate(selected):
                value = group[f"{partition}_{metric}_mean"]
                if value is None:
                    continue
                color = "#737373" if kind == "reference" else "#7c3aed" if group["stage"] == "context" else "#2563eb"
                std = group[f"{partition}_{metric}_std"]
                axis.errorbar(position, value * multiplier, yerr=(std or 0) * multiplier,
                              color=color, fmt="o", capsize=3)
            names = [("ref: " if kind == "reference" else "") + group["experiment_name"].replace("_", " ")
                     for kind, group in selected]
            axis.set_xticks(np.arange(len(names)), names, rotation=45, ha="right", fontsize=8)
            axis.set_title(f"{shared._policy_label(policy)}\n{title}", fontsize=10)
            axis.set_ylabel("Percent" if metric == "non_tie_accuracy" else "Cross-entropy")
            axis.grid(axis="y", alpha=.2)
    figure.suptitle("Embedding-only inputs: blue/purple = new models; gray = previous references; mean ± seed SD")
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "overview.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _markdown(groups, references, winners, context_winners, comparisons, expected_seeds, oov_summary):
    lines = ["# Learnable player embeddings without fixed player statistics", "",
        "The new models use **player IDs and stint duration**, plus pre-stint context in the context variants. They do **not** use the 507 fixed player statistics, their tensors, or their normalization. One shared learned vector represents each training player across stints, teams, and seasons; unseen players use the masked zero identity.", "",
        "The output is expected home outcome credit: **home win=1, tie=0.5, home loss=0**. Cross-entropy and calibration target this credit, not literal outright-win probability.", "",
        f"Seeds: {', '.join(map(str, expected_seeds))}. Tables show mean ± sample SD across fitted seeds. All model/regularization choices use **mean dev outcome BCE only**. Test results describe frozen models and do not choose winners.", "",
        "## Dev-selected embedding-only models", "",
        "| Split policy | Scope | Selected experiment | Mean dev BCE |", "| --- | --- | --- | ---: |"]
    for row in winners:
        lines.append(f"| {shared._policy_label(row['split_policy'])} | Overall | {row['experiment_name']} | {row['dev_outcome_bce_mean']:.6f} |")
    for row in context_winners:
        lines.append(f"| {shared._policy_label(row['split_policy'])} | {'With context' if row['use_context'] else 'Without context'} | {row['experiment_name']} | {row['dev_outcome_bce_mean']:.6f} |")
    for partition in ("dev", "test", "train"):
        lines += ["", f"## {partition.capitalize()} metrics", "",
            "| Split policy | Model | Source | Seeds available | Outcome BCE | Non-tied accuracy | Score MSE |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for kind, rows in (("Embedding only", groups), ("Previous reference", references)):
            for row in rows:
                lines.append(f"| {shared._policy_label(row['split_policy'])} | {row['experiment_name']} | {kind} | {row['partition_seed_counts'][partition]}/{len(expected_seeds)} | {_fmt(row[f'{partition}_outcome_bce_mean'], row[f'{partition}_outcome_bce_std'])} | {_fmt(row[f'{partition}_non_tie_accuracy_mean'], row[f'{partition}_non_tie_accuracy_std'], True)} | {_fmt(row[f'{partition}_score_mse_mean'], row[f'{partition}_score_mse_std'])} |")
        if any(row["partition_seed_counts"][partition] < len(expected_seeds) for row in groups):
            lines += ["", f"{partition.capitalize()} coverage is incomplete; absent results are not inferred."]
    lines += ["", "## Paired frozen-test comparisons", "",
        "The candidate in each row is selected using mean dev BCE within its context condition, or is the new overall dev winner. References are previously frozen models. Pairing requires identical game/stint identities, point labels, credits and fitted seeds. Saved durations must agree exactly or within one float32 ULP under the documented numerical rounding exception. Deltas are candidate minus reference; negative BCE and positive accuracy favor the new embedding-only model.", "",
        "| Split policy | Reference → embedding-only candidate | Δ BCE [95% interval] | Δ accuracy [95% interval], pp | Games |",
        "| --- | --- | ---: | ---: | ---: |"]
    for row in comparisons:
        if row["status"] != "complete":
            lines.append(f"| {shared._policy_label(row['split_policy'])} | {row['reference']} → {row['candidate']} | Pending | Pending | — |")
            continue
        effect = row["paired_test"]
        bce, accuracy = effect["outcome_bce"], effect["non_tie_accuracy"]
        bce_text = f"{bce['delta']:+.6f} [{bce['ci95'][0]:+.6f}, {bce['ci95'][1]:+.6f}]"
        acc_text = (f"{100*accuracy['delta']:+.3f} [{100*accuracy['ci95'][0]:+.3f}, {100*accuracy['ci95'][1]:+.3f}]"
                    if accuracy else "Undefined: no non-ties")
        lines.append(f"| {shared._policy_label(row['split_policy'])} | {row['reference']} → {row['candidate']} | {bce_text} | {acc_text} | {effect['games']} |")
    lines += ["", "Intervals resample whole games, averaging per-stint losses/correctness over fitted seeds before resampling. They are not ensemble predictions, condition on these fitted models, exclude full training/model-selection uncertainty, and are not corrected for multiple comparisons.", "",
        "## Learned-vector diagnostics", "",
        "These are DEV-only frozen-model perturbations. Positive masked/shuffled ΔBCE indicates that removing/mismatching identity worsens the model. Vector magnitude alone does not establish useful predictive structure.", "",
        "| Split policy | Experiment | Median norm | Initial median norm | Median displacement | Masked DEV ΔBCE | Shuffled DEV ΔBCE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in groups:
        diagnostic = row.get("embedding_diagnostics")
        if diagnostic:
            lines.append(f"| {shared._policy_label(row['split_policy'])} | {row['experiment_name']} | {_fmt(diagnostic['median_norm_mean'])} | {_fmt(diagnostic['initial_median_norm_mean'])} | {_fmt(diagnostic['median_displacement_mean'])} | {_fmt(diagnostic['masked_dev_bce_delta_mean'])} | {_fmt(diagnostic['shuffled_dev_bce_delta_mean'])} |")
    if oov_summary:
        lines += ["", "## Unseen-player test coverage", "",
            "For each overall dev-selected model, this table separates stints whose ten players all occurred in training from stints containing at least one unseen player. Counts are unique test stints; metrics are mean ± seed SD and accuracy excludes ties. An unseen player's identity vector is masked to zero, with no statistics fallback. These descriptive groups differ in player/time composition and do not isolate the causal effect of missing identity.", "",
            "| Split policy | Selected model | Test subset | Stints | Share | Non-ties | Outcome BCE | Non-tied accuracy |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in oov_summary:
            lines.append(f"| {shared._policy_label(row['split_policy'])} | {row['experiment_name']} | {row['subset']} | {row['examples']:,} | {100*row['fraction']:.2f}% | {row['non_tied_examples']:,} | {_fmt(row['outcome_bce_mean'], row['outcome_bce_std'])} | {_fmt(row['non_tie_accuracy_mean'], row['non_tie_accuracy_std'], True)} |")
        if any(row["too_small_for_comparison"] for row in oov_summary):
            lines += ["", "The shuffled unseen-player group contains only one stint and is too small for a performance conclusion."]
    lines += ["", "## Interpretation and controls", "",
        "- Six seasons and the inclusive ≥60-second cohort are reused, with original split membership. Batch size is 2,024 and labels are 1/0.5/0 throughout.",
        "- The shared learned eight-dimensional identity vectors are the new models' only player representation. There is no 507-feature statistics path or fallback for an unseen player.",
        "- L2 settings within each context condition share initial weights for the same seed. Context conditions have different input/head widths and are not required to share whole-network hashes.",
        "- The new loader divides float64 audit seconds by 60 before casting minutes to float32; previous references cast seconds to float32 before dividing by float32(60). Independent audit checks confirm the same physical seconds and exact agreement with each convention. Pairing permits only adjacent float32 durations (at most one ULP), a numerical difference of at most 0.000029 seconds in this study; predictions and checkpoints are not modified.",
        "- Context is the validated starting state: score margin, clock/period, starter count, and fixed interactions. No points scored during the current stint enter prediction.",
        "- Non-tied accuracy excludes actual ties, while all ties remain in BCE and squared error. An exactly neutral prediction counts as wrong on an actual non-tie.",
        "- The new models use no same-season-final player statistics, so they do not inherit that feature-timing lookahead. Previous statistics-based references do use those features; this is an input comparison, not a strictly matched feature-timing forecasting experiment.",
        "- All predictions remain conditional on actual stint duration. A forecast before the stint needs an assumed or predicted duration. Random stint partitions can share games, and one global vector per player cannot isolate season-specific ability.",
        "- The previous additive references start at zero and use fixed order without stochastic layers. Their repeated seeds are deterministic controls; zero seed SD does not imply robust player-ability estimates.",
        "- Nearest-player vectors and scalar effects, when inspected, describe model associations rather than causal ability rankings.", "",
        "[Overview](overview.png) · [Grouped metrics](comparison.csv) · [Paired effects and complete summaries](CI.json)", ""]
    return "\n".join(lines)


def run(run_root, reference_root=DEFAULT_REFERENCE, bootstrap_repeats=1000, expected_seeds=(42, 43, 44)):
    root = Path(run_root).resolve()
    _require(isinstance(bootstrap_repeats, int) and not isinstance(bootstrap_repeats, bool)
             and bootstrap_repeats > 0, "Bootstrap repeats must be a positive integer")
    _require(bool(expected_seeds) and list(expected_seeds) == sorted(set(expected_seeds))
             and all(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 for seed in expected_seeds),
             "Expected seeds must be sorted unique nonnegative integers")
    _require(root.is_dir(), f"Run root does not exist: {root}")
    runs = _discover(root)
    groups = shared._aggregate(runs, expected_seeds)
    winners, context_winners = _choose(groups, runs)
    references = _references(reference_root)
    reference_groups = shared._aggregate(references, expected_seeds) if references else []
    comparisons = _reference_comparisons(runs, references, winners, context_winners, bootstrap_repeats)
    oov_summary = _oov_summary(runs, winners)
    overview = _plot(root, groups, reference_groups)
    comparison_path = root / "comparison.csv"
    rows = [dict(source=source, **{key: value for key, value in group.items()
                                 if key not in {"embedding_diagnostics", "partition_seed_counts"}})
            for source, selected in (("embedding_only", groups), ("reference", reference_groups)) for group in selected]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with comparison_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(run_count=len(runs), test_evaluated_runs=sum("test" in row["metrics"] for row in runs),
        selection_metric="mean_dev_outcome_bce", expected_seeds=list(expected_seeds),
        duration_pairing="exact or adjacent float32 minutes; at most one ULP for seconds-to-minutes rounding",
        uses_fixed_player_statistics=False, reference_root=str(Path(reference_root).resolve()) if reference_root else None,
        groups=groups, reference_groups=reference_groups, winners=winners, context_winners=context_winners,
        reference_comparisons=comparisons, oov_test_summary=oov_summary)
    ci_path = root / "CI.json"
    _write(ci_path, summary)
    result_path = root / "RESULTS.md"
    result_path.write_text(_markdown(groups, reference_groups, winners, context_winners, comparisons, expected_seeds, oov_summary))
    return summary | dict(results=str(result_path), comparison=str(comparison_path),
                          confidence_intervals=str(ci_path), overview=str(overview))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.run_root, args.reference_root, args.bootstrap_repeats)
    print(json.dumps({key: value for key, value in result.items() if key in {
        "run_count", "test_evaluated_runs", "selection_metric", "results", "comparison", "confidence_intervals", "overview"}}, indent=2))


if __name__ == "__main__":
    main()
