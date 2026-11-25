"""Report BCE-only identity-size and attention comparisons on matched games."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_attention128_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data
from experiments.stints_model_improvements import report as shared
from experiments.stints_outcome_labels.report import _validate_metrics, _cohort_fingerprint
from experiments.stints_outcome_labels.metrics import calibration


LABELS = dict(mlp_32="32D MLP width control", mlp_128="128D MLP", set_128="128D teammate set attention",
              cross_128="128D teammate + opponent cross-attention")
REFERENCE = data.REPO/"experiments/whole_game_player_vectors/outputs/shuffled_507_plus32/bce"


def discover(root):
    matrix = data.read(root/"matrix.json")
    specs = {s["experiment_name"]:s for s in matrix["specifications"]}
    expected = {(name, seed) for name in specs for seed in matrix["seeds"]}
    rows, seen, common, cohorts = [], set(), {}, {}
    source = None
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        output = path.parent
        config, metrics = data.read(output/"config.json"), data.read(path)
        key = config["experiment_name"], config["seed"]
        data.require(key in expected and key not in seen, "Unexpected/duplicate BCE attention run")
        seen.add(key)
        spec = specs[key[0]]
        data.require(config.get("model_config", {}).get("architecture") == spec["architecture"]
            and config["model_config"].get("player_embedding_dim") == spec["player_embedding_dim"]
            and config["model_config"].get("feature_count") == 507, "Model dimensions/architecture differ")
        data.require(config.get("loss") == "binary_crossentropy" and config.get("auxiliary_losses") == []
            and config.get("sample_unit") == "game" and config.get("split_policy") == "random_game_permutation"
            and config.get("split_seed") == matrix["split_seed"] and config.get("data_dir") == matrix["data_dir"]
            and config.get("minute_share_input") is True and config.get("actual_coplay_used") is False
            and config.get("checkpoint_metric") == "val_outcome_bce", "BCE/minute/split provenance differs")
        data.require(config.get("uses_fixed_player_statistics") is True and set(config.get("model_input_names", [])) == {
            f"{side}_{kind}" for side in ("home", "away") for kind in ("stats", "ids", "weights")},
            "Fixed features or player/minute input names differ")
        source = config["input_sha256"] if source is None else source
        data.require(config["input_sha256"] == source, "Training sources differ")
        if spec["player_embedding_dim"] == 128:
            data.require(common.setdefault(key[1], config["initial_components"]) == config["initial_components"],
                         "128D common initial parameters differ")
        for partition in ("train", "dev", "test"):
            if partition not in metrics:
                continue
            values = metrics[partition]
            for kind in ("metrics", "baseline"):
                _validate_metrics(values[kind], f"{output}/{partition}/{kind}")
            data.require(values["metrics"]["examples"] == matrix["split_counts"][partition]
                         and values["metrics"]["tied_examples"] == 0, "Whole-game metric counts differ")
            if partition in {"dev", "test"}:
                fingerprint = _cohort_fingerprint(output, partition, values["metrics"]["examples"])
                data.require(cohorts.setdefault(partition, fingerprint) == fingerprint, "Prediction cohorts differ")
        rows.append(dict(directory=output, config=config, metrics=metrics, experiment=key[0], seed=key[1],
            policy="random_game_permutation", stage="whole_game", diagnostics=data.read(output/"embedding_diagnostics.json")
            if (output/"embedding_diagnostics.json").exists() else None))
    data.require(seen == expected and len(rows) == matrix["expected_runs"], "Complete all declared attention fits")
    return matrix, rows


def dev_winner(groups):
    return min(groups, key=lambda row:(row["dev_outcome_bce_mean"], row["experiment_name"]))


def _fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{100*value:.2f}%" if percent else f"{value:.6f}"


def run(run_root, reference_root=REFERENCE, repeats=1000):
    root = Path(run_root).resolve()
    matrix, rows = discover(root)
    groups = shared._aggregate(rows, tuple(matrix["seeds"]))
    groups.sort(key=lambda row:list(LABELS).index(row["experiment_name"]))
    for group in groups:
        config = next(r["config"] for r in rows if r["experiment"] == group["experiment_name"])
        group["parameters"] = config["parameter_count"]
    winner = dev_winner(groups)
    index = {(row["experiment"],row["seed"]):row for row in rows}
    comparisons = []
    plans = (("mlp_32", "mlp_128"), ("mlp_128", "set_128"), ("set_128", "cross_128"), ("mlp_128", "cross_128"))
    for baseline, candidate in plans:
        before = {s:index[(baseline,s)]["directory"] for s in matrix["seeds"]}
        after = {s:index[(candidate,s)]["directory"] for s in matrix["seeds"]}
        for seed in matrix["seeds"]:
            shared._aligned(shared.load_predictions(before[seed], "dev"), shared.load_predictions(after[seed], "dev"))
        record = dict(baseline=baseline, candidate=candidate)
        if all("test" in r["metrics"] for r in rows):
            record["paired_test"] = shared.paired_game_bootstrap(before, after, repeats=repeats)
            record["paired_test"]["averaging"] = "mean per-game loss/correctness over fitted seeds; not an ensemble"
        comparisons.append(record)
    previous = None
    if reference_root is not None and all("test" in r["metrics"] for r in rows):
        reference_root = Path(reference_root)
        paths = {s:reference_root/f"seed_{s}" for s in matrix["seeds"]}
        if all((p/"test_predictions.npz").exists() for p in paths.values()):
            measured = [data.read(p/"metrics.json") for p in paths.values()]
            paired = shared.paired_game_bootstrap(paths,
                {s:index[(winner["experiment_name"],s)]["directory"] for s in matrix["seeds"]}, repeats=repeats)
            paired["averaging"] = "mean per-game loss/correctness over fitted seeds; not an ensemble"
            previous = dict(label="Previous compact 32D MLP, BCE only", reference_root=str(reference_root),
                test_bce_mean=float(np.mean([m["test"]["metrics"]["outcome_bce"] for m in measured])),
                test_accuracy_mean=float(np.mean([m["test"]["metrics"]["non_tie_accuracy"] for m in measured])),
                candidate=winner["experiment_name"], paired_test=paired)
    summary = dict(run_count=len(rows), test_evaluated_runs=sum("test" in r["metrics"] for r in rows),
        split_seed=matrix["split_seed"], training_seeds=matrix["seeds"], split_counts=matrix["split_counts"],
        loss="BCE only", selection_metric="mean_dev_outcome_bce", groups=groups, winner=winner,
        comparisons=comparisons, previous_compact_mlp=previous)
    shared._write(root/"CI.json", summary)
    flattened = [{k:v for k,v in g.items() if k not in {"embedding_diagnostics", "partition_seed_counts"}} for g in groups]
    with (root/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    short = ["32D MLP", "128D MLP", "128D set", "128D self/cross"]
    for axis,metric,scale,title in ((axes[0],"outcome_bce",1.,"Frozen test BCE"),
                                   (axes[1],"non_tie_accuracy",100.,"Frozen test accuracy (%)")):
        for i,g in enumerate(groups):
            if g[f"test_{metric}_mean"] is not None:
                axis.errorbar(i, g[f"test_{metric}_mean"]*scale,
                    yerr=g[f"test_{metric}_std"]*scale, fmt="o", capsize=4)
        axis.set_xticks(range(4), short, rotation=15, ha="right", fontsize=9)
        axis.set_title(title)
        axis.grid(alpha=.2)
    axes[2].plot([0,1],[0,1], color="#777", linestyle="--")
    for g in groups:
        if g["test_outcome_bce_mean"] is None:
            continue
        predictions = [shared.load_predictions(index[(g["experiment_name"],s)]["directory"]) for s in matrix["seeds"]]
        bins = calibration(np.concatenate([p["points"] for p in predictions]), np.concatenate([p["score"] for p in predictions]))
        axes[2].plot([b["mean_prediction"] for b in bins if b["count"]],
            [b["observed_credit"] for b in bins if b["count"]], marker="o", markersize=3, label=g["experiment_name"])
    axes[2].set(xlabel="Predicted home-win probability", ylabel="Observed home-win fraction", title="Calibration across fitted seeds")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=.2)
    figure.suptitle("Whole-game BCE only: actual minutes in player inputs, attention key priors, and final pooling")
    figure.tight_layout(rect=(0,0,1,.95))
    figure.savefig(root/"overview.png", dpi=160)
    plt.close(figure)
    curves, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis,g in zip(axes.flat, groups):
        for seed in matrix["seeds"]:
            path = index[(g["experiment_name"],seed)]["directory"]/"history.csv"
            if path.exists():
                history = pd.read_csv(path)
                line, = axis.plot(history.epoch+1, history.val_outcome_bce, label=f"seed {seed} dev")
                axis.plot(history.epoch+1, history.outcome_bce, color=line.get_color(), linestyle="--", alpha=.6)
        axis.set(title=LABELS[g["experiment_name"]], xlabel="Epoch", ylabel="BCE")
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    curves.suptitle("Dev BCE solid; online training BCE dashed; checkpoints chosen on dev")
    curves.tight_layout(rect=(0,0,1,.95))
    curves.savefig(root/"learning_curves.png", dpi=150)
    plt.close(curves)
    lines = ["# Whole games: 128D identities, set attention and opponent cross-attention", "",
        "All models use **507 fixed player statistics**, globally shared NBA-player identity embeddings, and actual player minutes. Loss is **BCE only**, with no point/margin auxiliaries and zero embedding L2. Inference outputs literal final home-win probability, including overtime.", "",
        "## Architecture and minutes", "",
        "- Shared player encoder: concatenate 507 statistics, the 32D/128D ID vector and one normalized minute share, then Dense(128, ReLU) → Dense(128, ReLU).",
        "- `mlp_32`/`mlp_128`: exact minute-weighted pooling, then the same comparison MLP. The 32D model is a fresh width-matched control; it differs from the older compact 32D model.",
        "- `set_128`: one shared teammate self-attention block, four heads, 128D states and 256D feed-forward layer, with residuals, layer norms and attention dropout 0.1; then exact minute pooling.",
        "- `cross_128`: teammate attention followed by one shared opponent cross-attention block. Home queries away and away queries home using the same pre-cross states, before pooling.",
        "- Attention probabilities use `softmax(QK/sqrt(32) + log(key minute share))`. Zero-minute keys and queries are masked. The final coefficients remain `minutes_i / sum_team_minutes`. No positional encodings or observed co-play matrices are used.",
        "- The forward/reverse shared comparison head is 512→128→64→1 with dropout 0.25 and a learned home bias. The 128D variants share initial embedding/encoder/head parameters within each seed; attention parameters are additional.", "",
        "## Protocol", "",
        f"One fixed shuffled whole-game partition, seed {matrix['split_seed']}: **{matrix['split_counts']['train']:,} train / {matrix['split_counts']['dev']:,} dev / {matrix['split_counts']['test']:,} test**. Four models × training seeds {matrix['seeds']} = twelve fits. Preprocessing is the existing train-profile-only state. Adam 0.001, batch 64, fixed order, up to 150 epochs, patience 20, min_delta 0.0001. All models freeze before test outcomes are opened; checkpoints and architecture ranking use dev BCE only.", "",
        "## Measured outcomes", "", "| Model | Parameters | Dev BCE | Test BCE | Test accuracy | Test Brier |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        lines.append(f"| {LABELS[g['experiment_name']]} | {g['parameters']:,} | {_fmt(g['dev_outcome_bce_mean'])} | {_fmt(g['test_outcome_bce_mean'])} ± {_fmt(g['test_outcome_bce_std'])} | {_fmt(g['test_non_tie_accuracy_mean'], True)} ± {100*(g['test_non_tie_accuracy_std'] or 0):.2f} pp | {_fmt(g['test_score_mse_mean'])} |")
    lines += ["", f"**Dev-selected architecture: {winner['experiment_name']}**, based on lowest mean dev BCE. Test accuracy does not choose the architecture. Seed SD describes fitting variability on one fixed test cohort, not independent test samples.", "",
        "## Paired game-bootstrap effects", "",
        "Candidate minus baseline; negative BCE and positive accuracy favor the candidate. Losses/correctness are averaged across fitted seeds before resampling whole games, not ensembled predictions. Intervals condition on the fitted models, exclude full training/model-selection uncertainty, and are not adjusted for multiple comparisons.", "",
        "| Baseline → candidate | Δ test BCE [95% interval] | Δ accuracy [95% interval], pp |", "| --- | ---: | ---: |"]
    for row in comparisons:
        if "paired_test" in row:
            b,a = row["paired_test"]["outcome_bce"],row["paired_test"]["non_tie_accuracy"]
            lines.append(f"| {row['baseline']} → {row['candidate']} | {b['delta']:+.6f} [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}] | {100*a['delta']:+.3f} [{100*a['ci95'][0]:+.3f}, {100*a['ci95'][1]:+.3f}] |")
    if previous:
        lines += ["", "## Earlier compact 32D MLP", "",
            f"The previous smaller 32D BCE model averaged {100*previous['test_accuracy_mean']:.2f}% accuracy and {previous['test_bce_mean']:.6f} BCE on the same test games. Its encoder/head were narrower and minute share was not an explicit player feature. Comparisons with it change multiple factors; the new 32D width control isolates embedding size more cleanly."]
    lines += ["", "## Identity reliance on dev", "", "| Model | Median vector norm | Masked Δ BCE | Shuffled Δ BCE |", "| --- | ---: | ---: | ---: |"]
    for g in groups:
        d = g.get("embedding_diagnostics")
        if d:
            lines.append(f"| {g['experiment_name']} | {_fmt(d['median_norm_mean'])} | {_fmt(d['masked_dev_bce_delta_mean'])} | {_fmt(d['shuffled_dev_bce_delta_mean'])} |")
    lines += ["", "## Scope", "",
        "This is retrospective: inputs contain season-final profiles and observed full-game participation/minutes. It does not establish pregame forecasting performance. The fixed test cohort was used in earlier exploratory studies. Attention describes roster context; full-game minutes do not identify which players actually shared the court, and attention/embedding values are not causal player effects.", "",
        "[Overview](overview.png) · [Learning curves](learning_curves.png) · [Grouped metrics](comparison.csv) · [Paired effects](CI.json)", ""]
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
