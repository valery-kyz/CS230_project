"""Dev-selected auxiliary targets with paired game-cluster test comparisons."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_point_auxiliary_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stints_model_improvements import report as shared


def select(groups, configurations):
    selected = []
    for mode in ("baseline", "home", "away", "combined"):
        candidates = [row for row in groups if row["complete"]
                      and configurations[row["experiment_name"]]["auxiliary_target"] == mode]
        if not candidates:
            raise ValueError(f"Missing complete three-seed family: {mode}")
        selected.append(min(candidates, key=lambda row: (row["dev_outcome_bce_mean"], row["experiment_name"])))
    return selected


def _plot(root, groups, selected):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for mode, color in (("home", "#2563eb"), ("away", "#d97706"), ("combined", "#15803d")):
        rows = sorted((g for g in groups if g["auxiliary_target"] == mode), key=lambda row: row["alpha"])
        axes[0].errorbar([g["alpha"] for g in rows], [g["dev_outcome_bce_mean"] for g in rows],
            yerr=[g["dev_outcome_bce_std"] for g in rows], label=mode, color=color, marker="o", capsize=3)
    baseline = next(row for row in selected if row["auxiliary_target"] == "baseline")
    axes[0].axhline(baseline["dev_outcome_bce_mean"], color="#666", linestyle="--", label="BCE baseline")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Auxiliary weight alpha")
    axes[0].set_ylabel("Dev outcome BCE")
    axes[0].legend(fontsize=8)
    for axis, metric, scale, title in ((axes[1], "outcome_bce", 1., "Frozen test outcome BCE"),
                                      (axes[2], "non_tie_accuracy", 100., "Frozen test non-tied accuracy (%)")):
        for index, row in enumerate(selected):
            value = row[f"test_{metric}_mean"]
            if value is not None:
                axis.errorbar(index, value*scale, yerr=row[f"test_{metric}_std"]*scale, fmt="o", capsize=4)
        axis.set_xticks(range(len(selected)), [row["auxiliary_target"] for row in selected])
        axis.set_title(title, fontsize=10)
    axes[0].set_title("Weight selection uses dev only", fontsize=10)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.suptitle("Shuffled stints: BCE plus home, away or averaged home/away Poisson NLL; mean ± seed SD")
    figure.tight_layout(rect=(0, 0, 1, .94))
    figure.savefig(root / "overview.png", dpi=160)
    plt.close(figure)


def _fmt(value, std=None, percent=False):
    if value is None:
        return "—"
    return ((f"{100*value:.2f}%" + (f" ± {100*std:.2f} pp" if std is not None else "")) if percent else
            f"{value:.6f}" + (f" ± {std:.6f}" if std is not None else ""))


def run(run_root, repeats=1000):
    root = Path(run_root).resolve()
    manifest = shared._read(root / "matrix.json")
    rows = shared._discover(root)
    if len(rows) != manifest["expected_runs"]:
        raise ValueError("Report requires the entire declared matrix")
    configs, initial, multitask_initial = {}, {}, {}
    for row in rows:
        config = row["config"]
        expected = {"home_ids", "away_ids", "minutes", "context"}
        if (row["policy"] not in {"random_stint_once", "random_stint_once_subset"}
                or config.get("uses_fixed_player_statistics") is not False
                or set(config.get("model_input_names", [])) != expected
                or config.get("auxiliary_reduction") != "mean over active home/away targets"):
            raise ValueError("Require matched, shuffled, statistics-free auxiliary runs")
        for seen, field in ((initial, "initial_weight_sha256"), (multitask_initial, "initial_multitask_sha256")):
            if not isinstance(config.get(field), str) or seen.setdefault(row["seed"], config[field]) != config[field]:
                raise ValueError("Initial weights differ within a seed")
        configs[row["experiment"]] = config
    groups = shared._aggregate(rows, tuple(manifest["seeds"]))
    for group in groups:
        group.update({key: configs[group["experiment_name"]][key] for key in ("alpha", "auxiliary_target")})
    selected = select(groups, configs)
    index = {(row["experiment"], row["seed"]): row for row in rows}
    baseline = next(g for g in selected if g["auxiliary_target"] == "baseline")
    effects = []
    for candidate in selected:
        if candidate["auxiliary_target"] == "baseline":
            continue
        before = {seed: index[(baseline["experiment_name"], seed)]["directory"] for seed in manifest["seeds"]}
        after = {seed: index[(candidate["experiment_name"], seed)]["directory"] for seed in manifest["seeds"]}
        for seed in manifest["seeds"]:
            shared._aligned(shared.load_predictions(before[seed], "dev"), shared.load_predictions(after[seed], "dev"))
        record = dict(auxiliary_target=candidate["auxiliary_target"], experiment_name=candidate["experiment_name"],
                      alpha=candidate["alpha"], selection="minimum mean dev outcome BCE across three seeds")
        if candidate["partition_seed_counts"]["test"] == baseline["partition_seed_counts"]["test"] == len(manifest["seeds"]):
            record["paired_test"] = shared.paired_game_bootstrap(before, after, repeats=repeats)
        effects.append(record)
    summary = dict(run_count=len(rows), test_evaluated_runs=sum("test" in r["metrics"] for r in rows),
        selection_metric="mean_dev_outcome_bce", seeds=manifest["seeds"], uses_fixed_player_statistics=False,
        groups=groups, selected=selected, comparisons=effects)
    shared._write(root / "CI.json", summary)
    with (root / "comparison.csv").open("w", newline="") as stream:
        flattened = [{k: v for k, v in g.items() if k not in {"embedding_diagnostics", "partition_seed_counts"}} for g in groups]
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    _plot(root, groups, selected)
    lines = ["# Home, away and combined point auxiliaries: shuffled data only", "",
        "All models use the same shared eight-dimensional learned player vectors, starting context and realized stint duration, without any of the 507 player statistics. Six seasons, inclusive ≥60-second stints, batch size 2,024, fixed training order and seeds 42/43/44 are unchanged.", "",
        "The primary loss is BCE on home outcome credit (home win=1, tie=0.5, home loss=0). Home-only and away-only auxiliaries use full Poisson NLL on their respective observed counts. Combined uses their **average**, so a fixed alpha has comparable total auxiliary weight. Point means are actual minutes times positive predicted rates. No separate margin loss is added.", "",
        "Weights 0.01, 0.1 and 1.0 are compared within each auxiliary family; alpha=0 is the fresh BCE-only control. Every variant has both auxiliary heads with identical seed-specific initialization. Inactive point outputs are untrained and their errors have no standalone interpretation. The inference model exports only the outcome score.", "",
        "## Dev-selected models", "",
        "Selection is by mean dev outcome BCE, never test accuracy or raw combined loss. All 30 checkpoints freeze before any final test evaluation. Tables show means ± sample SD across the three fitted seeds; accuracy excludes actual ties.", "",
        "| Target | Alpha | Dev BCE | Test BCE | Test accuracy |", "| --- | ---: | ---: | ---: | ---: |"]
    for g in selected:
        lines.append(f"| {g['auxiliary_target']} | {g['alpha']:g} | {_fmt(g['dev_outcome_bce_mean'], g['dev_outcome_bce_std'])} | {_fmt(g['test_outcome_bce_mean'], g['test_outcome_bce_std'])} | {_fmt(g['test_non_tie_accuracy_mean'], g['test_non_tie_accuracy_std'], True)} |")
    best = min(selected, key=lambda g: (g["dev_outcome_bce_mean"], g["experiment_name"]))
    lines += ["", f"The lowest mean dev BCE selects **{best['auxiliary_target']}**, alpha={best['alpha']:g}."]
    effect = next((row.get("paired_test") for row in effects
                   if row["experiment_name"] == best["experiment_name"]), None)
    if effect:
        bce, accuracy = effect["outcome_bce"], effect["non_tie_accuracy"]
        if bce["ci95"][1] < 0:
            lines += ["Its paired test BCE interval is below zero, supporting a small reduction in outcome cross-entropy conditional on these fitted models."]
        if accuracy and accuracy["ci95"][0] <= 0 <= accuracy["ci95"][1]:
            lines += ["Its accuracy interval includes zero improvement; these results do not establish a direction-accuracy gain."]
    lines += ["", "## Paired effects versus the fresh BCE-only control", "",
        "Candidate minus baseline; negative BCE and positive accuracy favor the auxiliary model. Whole games are resampled, averaging per-stint loss/correctness across seeds first. These intervals condition on the fitted models, exclude model-selection/training uncertainty, and are not corrected for multiple comparisons.", "",
        "| Target | Δ test BCE [95% interval] | Δ accuracy [95% interval], pp |", "| --- | ---: | ---: |"]
    for row in effects:
        paired = row.get("paired_test")
        if paired:
            b, a = paired["outcome_bce"], paired["non_tie_accuracy"]
            lines.append(f"| {row['auxiliary_target']} | {b['delta']:+.6f} [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}] | {100*a['delta']:+.3f} [{100*a['ci95'][0]:+.3f}, {100*a['ci95'][1]:+.3f}] |")
    lines += ["", "## Every auxiliary weight", "", "| Target | Alpha | Dev BCE | Test BCE | Test accuracy |", "| --- | ---: | ---: | ---: | ---: |"]
    for g in sorted(groups, key=lambda g: (g["auxiliary_target"], g["alpha"])):
        lines.append(f"| {g['auxiliary_target']} | {g['alpha']:g} | {_fmt(g['dev_outcome_bce_mean'])} | {_fmt(g['test_outcome_bce_mean'])} | {_fmt(g['test_non_tie_accuracy_mean'], percent=True)} |")
    lines += ["", "## Identity reliance on dev", "", "| Selected target | Median vector norm | Masked ΔBCE | Shuffled ΔBCE |", "| --- | ---: | ---: | ---: |"]
    for g in selected:
        d = g["embedding_diagnostics"]
        if d:
            lines.append(f"| {g['auxiliary_target']} | {_fmt(d['median_norm_mean'])} | {_fmt(d['masked_dev_bce_delta_mean'])} | {_fmt(d['shuffled_dev_bce_delta_mean'])} |")
    lines += ["", "## Scope", "",
        "- These are stint experiments, not quarter-level experiments. The output is expected half-credit, not literal outright-win probability.",
        "- No season-final player statistics enter the new models. Predictions remain conditional on realized duration; shuffled stints can share games across partitions.",
        "- The test cohort has already been used in earlier exploratory studies. Fresh temporal holdout data would be needed for a final forecasting claim.",
        "", "[Overview](overview.png) · [All grouped metrics](comparison.csv) · [Paired effects](CI.json)", ""]
    (root / "RESULTS.md").write_text("\n".join(lines))
    return summary | dict(results=str(root / "RESULTS.md"), overview=str(root / "overview.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({key: result[key] for key in ("run_count", "test_evaluated_runs", "results")})


if __name__ == "__main__":
    main()
