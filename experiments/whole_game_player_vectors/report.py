"""Whole-game outcome metrics and paired loss/identity ablations."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_player_vectors_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stints_model_improvements import report as shared
from experiments.stints_outcome_labels.report import _validate_metrics, _cohort_fingerprint
from experiments.stints_outcome_labels.metrics import score_metrics, calibration
from . import data


LABELS = dict(combined="507 stats + 32D IDs, combined loss", bce="507 stats + 32D IDs, BCE only",
              no_identity_combined="507 stats, IDs disabled, combined loss")
DEFAULT_REFERENCE = data.REPO/"experiments/whole_game_shuffled/outputs_6seasons"


def discover(root):
    matrix = data.read(root/"matrix.json")
    expected = {(spec["experiment_name"], seed) for spec in matrix["specifications"] for seed in matrix["seeds"]}
    rows, seen, fingerprint, initial, source = [], set(), {}, {}, None
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        directory = path.parent
        config, metrics = data.read(directory/"config.json"), data.read(path)
        key = config["experiment_name"], config["seed"]
        data.require(key in expected and key not in seen, "Unexpected or duplicate whole-game run")
        seen.add(key)
        data.require(config.get("sample_unit") == "game" and config.get("split_policy") == "random_game_permutation"
            and config.get("data_dir") == matrix["data_dir"] and config.get("split_seed") == matrix["split_seed"]
            and config.get("uses_fixed_player_statistics") is True and config.get("checkpoint_metric") == "val_outcome_bce",
            "Whole-game run provenance differs")
        data.require(config.get("model_config", {}).get("feature_count") == 507
            and config["model_config"].get("player_embedding_dim") == 32
            and set(config.get("model_input_names", [])) == {"home_stats", "away_stats", "home_ids", "away_ids",
                "home_weights", "away_weights", "minutes"}, "Require exactly 507 fixed + 32 learned player features")
        if source is None:
            source = config["input_sha256"]
        data.require(config["input_sha256"] == source, "Whole-game training sources differ")
        for field in ("initial_weight_sha256", "initial_multitask_sha256"):
            init_key = config["seed"], field
            data.require(initial.setdefault(init_key, config[field]) == config[field], "Matched initial weights differ")
        for partition in ("train", "dev", "test"):
            if partition not in metrics:
                continue
            result = metrics[partition]
            _validate_metrics(result["metrics"], f"{directory}/{partition}")
            _validate_metrics(result["baseline"], f"{directory}/{partition}/baseline")
            data.require(result["metrics"]["tied_examples"] == 0, "Whole-game finals must be decisive")
            data.require(result["metrics"]["examples"] == matrix["split_counts"][partition],
                         "Metric counts differ from the fixed whole-game split")
            if partition in {"dev", "test"}:
                value = _cohort_fingerprint(directory, partition, result["metrics"]["examples"])
                data.require(fingerprint.setdefault(partition, value) == value, "Whole-game cohorts differ")
        rows.append(dict(directory=directory, config=config, metrics=metrics, experiment=key[0], seed=key[1],
            policy="random_game_permutation", stage="whole_game",
            diagnostics=data.read(directory/"embedding_diagnostics.json") if (directory/"embedding_diagnostics.json").exists() else None))
    data.require(seen == expected and len(rows) == matrix["expected_runs"], "Complete all declared whole-game fits")
    return matrix, rows


def old_reference(root, rows):
    if root is None or any("test" not in row["metrics"] for row in rows):
        return None
    directory = Path(root)/"mean_pool_seed42"
    if not (directory/"test_predictions.npz").exists():
        return None
    current = shared.load_predictions(rows[0]["directory"])
    with np.load(directory/"test_predictions.npz", allow_pickle=False) as archive:
        order = np.argsort(archive["game_ids"].astype(str))
        games = archive["game_ids"].astype(str)[order]
        margin = archive["target_margin"][order]
        logits = archive["logits"][order]
    data.require(np.array_equal(games, current["games"])
        and np.array_equal(margin, current["points"][:, 0]-current["points"][:, 1]), "Earlier MLP uses different test games")
    values = score_metrics(current["points"], 1./(1.+np.exp(-np.clip(logits, -700, 700))))
    return dict(label="Earlier pooled MLP, no identity table (single fit, seed 42)", directory=str(directory), metrics=values)


def _fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{100*value:.2f}%" if percent else f"{value:.6f}"


def run(run_root, reference_root=DEFAULT_REFERENCE, repeats=1000):
    root = Path(run_root).resolve()
    matrix, rows = discover(root)
    groups = shared._aggregate(rows, tuple(matrix["seeds"]))
    groups.sort(key=lambda g: list(LABELS).index(g["experiment_name"]))
    index = {(r["experiment"], r["seed"]):r for r in rows}
    comparisons = []
    for baseline in ("bce", "no_identity_combined"):
        before = {seed:index[(baseline, seed)]["directory"] for seed in matrix["seeds"]}
        after = {seed:index[("combined", seed)]["directory"] for seed in matrix["seeds"]}
        result = dict(baseline=baseline, candidate="combined")
        if all("test" in row["metrics"] for row in rows):
            result["paired_test"] = shared.paired_game_bootstrap(before, after, repeats=repeats)
        comparisons.append(result)
    reference = old_reference(reference_root, rows)
    summary = dict(run_count=len(rows), test_evaluated_runs=sum("test" in r["metrics"] for r in rows),
        data_dir=matrix["data_dir"], split_seed=matrix["split_seed"], training_seeds=matrix["seeds"],
        split_counts=matrix["split_counts"], selection_metric="dev_outcome_bce",
        groups=groups, comparisons=comparisons, earlier_single_fit_reference=reference)
    shared._write(root/"CI.json", summary)
    flattened = [{k:v for k,v in row.items() if k not in {"embedding_diagnostics", "partition_seed_counts"}} for row in groups]
    with (root/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, metric, scale, title in ((axes[0], "outcome_bce", 1., "Frozen test BCE"),
                                      (axes[1], "non_tie_accuracy", 100., "Frozen test accuracy (%)")):
        for i, group in enumerate(groups):
            value = group[f"test_{metric}_mean"]
            if value is not None:
                axis.errorbar(i, value*scale, yerr=group[f"test_{metric}_std"]*scale, fmt="o", capsize=4)
        axis.set_xticks(range(3), ["32D + combined", "32D + BCE", "IDs disabled"], fontsize=9)
        axis.set_title(title)
        axis.grid(alpha=.2)
    axes[2].plot([0, 1], [0, 1], color="#777", linestyle="--")
    for group in groups:
        name = group["experiment_name"]
        if group["test_outcome_bce_mean"] is not None:
            predictions = [shared.load_predictions(index[(name, seed)]["directory"]) for seed in matrix["seeds"]]
            bins = calibration(np.concatenate([p["points"] for p in predictions]), np.concatenate([p["score"] for p in predictions]))
            axes[2].plot([b["mean_prediction"] for b in bins if b["count"]],
                         [b["observed_credit"] for b in bins if b["count"]], marker="o", label=name, markersize=3)
    axes[2].set(xlabel="Predicted home-win probability", ylabel="Observed home-win fraction", title="Calibration across fitted seeds")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=.2)
    figure.suptitle("Whole games: 507 static features + 32D learned player IDs; actual-minute pooling; mean ± seed SD")
    figure.tight_layout(rect=(0, 0, 1, .95))
    figure.savefig(root/"overview.png", dpi=160)
    plt.close(figure)
    lines = ["# Whole-game MLP: 507 fixed features + 32 learned player features", "",
        "The requested model concatenates 507 normalized player-season features and one global learned 32D vector per NBA player. A shared 539→64→32 MLP encodes every roster player. Team pooling weights each encoded player by observed individual minutes divided by total team player minutes. Zero-minute padding contributes zero. The same player ID is reused across teams, games and seasons; unseen players retain fixed statistics with zero identity.", "",
        "The comparison MLP sees home/away summaries, their difference and elementwise product; its shared forward-minus-reverse scorer has a learned home bias. Training adds a shared positive scoring-rate head for both teams, multiplied by actual game duration including overtime. Inference exports one final home-win probability. Whole-game finals contain no ties.", "",
        "## Protocol", "",
        f"One fixed shuffled whole-game partition, seed {matrix['split_seed']}: **{matrix['split_counts']['train']:,} train / {matrix['split_counts']['dev']:,} dev / {matrix['split_counts']['test']:,} test**. Training seeds: {matrix['seeds']}. Unlike the earlier whole-game study, initialization seeds do not change the game partition here. Means ± sample SD describe training-seed variability on this fixed holdout.", "",
        "The selected stint objective is reused: **BCE + (PoissonNLL(home) + PoissonNLL(away))/2**, auxiliary weight 1. The BCE-only control keeps the architecture and initial weights, setting the auxiliary weight to zero. The no-identity control uses the combined loss and zero IDs throughout. Point outputs of the BCE-only model are untrained.", "",
        "Adam 0.001; batch size 64; dropout 0.25; up to 150 epochs; patience 20; min_delta 0.0001; fixed training order. Checkpoints minimize dev outcome BCE. All nine checkpoints and their hashes are locked before test outcomes are loaded. Input normalization is the existing train-profile-only preprocessing; input fingerprints and alignment are checked.", "",
        "## Outcome results", "", "| Model | Train BCE | Dev BCE | Test BCE | Test accuracy | Test Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        lines.append(f"| {LABELS[group['experiment_name']]} | {_fmt(group['train_outcome_bce_mean'])} | {_fmt(group['dev_outcome_bce_mean'])} | {_fmt(group['test_outcome_bce_mean'])} ± {_fmt(group['test_outcome_bce_std'])} | {_fmt(group['test_non_tie_accuracy_mean'], True)} ± {100*(group['test_non_tie_accuracy_std'] or 0):.2f} pp | {_fmt(group['test_score_mse_mean'])} |")
    if reference:
        v = reference["metrics"]
        lines += ["", f"Earlier pooled MLP on these exact test games: **{100*v['non_tie_accuracy']:.2f}% accuracy**, BCE **{v['outcome_bce']:.6f}**. This is one earlier fit (seed 42), with a different encoder/head and training protocol; it is a contextual benchmark, not a matched identity/loss ablation."]
    lines += ["", "## Paired effects of the requested model", "",
        "Candidate minus control, with whole-game bootstrap 95% intervals conditional on the fitted models. Losses/correctness are averaged over training seeds before game resampling. These are not ensemble predictions; intervals exclude full training/model-selection uncertainty and are not adjusted for multiple comparisons.", "",
        "| Control → requested model | Δ test BCE [95% interval] | Δ accuracy [95% interval], pp |", "| --- | ---: | ---: |"]
    for row in comparisons:
        effect = row.get("paired_test")
        if effect:
            b, a = effect["outcome_bce"], effect["non_tie_accuracy"]
            lines.append(f"| {row['baseline']} → combined | {b['delta']:+.6f} [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}] | {100*a['delta']:+.3f} [{100*a['ci95'][0]:+.3f}, {100*a['ci95'][1]:+.3f}] |")
    lines += ["", "## Learned identities on dev", "", "| Model | Median vector norm | Masked Δ BCE | Shuffled Δ BCE |", "| --- | ---: | ---: | ---: |"]
    for group in groups:
        d = group.get("embedding_diagnostics")
        if d:
            lines.append(f"| {group['experiment_name']} | {_fmt(d['median_norm_mean'])} | {_fmt(d['masked_dev_bce_delta_mean'])} | {_fmt(d['shuffled_dev_bce_delta_mean'])} |")
    lines += ["", "## Interpretation", "",
        "- This is a **retrospective** analysis: same-season-final statistics, actual game participation/minutes and actual game duration include information unavailable before tipoff. The results do not establish pregame forecasting performance.",
        "- Whole games stay intact across the split. Every roster player with positive minutes contributes; no 60-second stint cutoff is applied to whole-game data.",
        "- Whole-game accuracy is not directly comparable to the earlier stint accuracies: the prediction horizon, cohort and inputs differ.",
        "- This test cohort was used in earlier exploratory studies. Player-vector associations do not identify causal player ability.", "",
        "[Overview](overview.png) · [Grouped metrics](comparison.csv) · [Paired effects](CI.json)", ""]
    (root/"RESULTS.md").write_text("\n".join(lines))
    return summary | dict(results=str(root/"RESULTS.md"), overview=str(root/"overview.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({k:result[k] for k in ("run_count", "test_evaluated_runs", "results")})


if __name__ == "__main__":
    main()
