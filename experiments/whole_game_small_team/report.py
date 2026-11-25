"""Compact player/team ablation, generalization gap and paired test effects."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR","/tmp/whole_game_small_team_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data as source
from experiments.stints_model_improvements import report as shared
from experiments.stints_outcome_labels.report import _validate_metrics,_cohort_fingerprint


LABELS = dict(player_team="Small 8D players + 4D teams",player_only="Same small model, teams disabled")
REFERENCE = source.REPO/"experiments/whole_game_player_vectors/outputs/shuffled_507_plus32/bce"


def discover(root):
    matrix = source.read(root/"matrix.json")
    specs = {s["experiment_name"]:s for s in matrix["specifications"]}
    expected = {(name,seed) for name in specs for seed in matrix["seeds"]}
    rows,seen,initial,cohorts = [],set(),{},{}
    provenance = None
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        directory = path.parent
        config,metrics = source.read(directory/"config.json"),source.read(path)
        key = config["experiment_name"],config["seed"]
        source.require(key in expected and key not in seen,"Unexpected or duplicate compact run")
        seen.add(key)
        source.require(config.get("team_disabled") == specs[key[0]]["team_disabled"]
            and config.get("model_config") == (matrix["config"]["model_config"] | specs[key[0]].get("model_config",{}))
            and config.get("loss") == "binary_crossentropy" and config.get("auxiliary_losses") == []
            and config.get("sample_unit") == "game" and config.get("minute_share_input") is True
            and config.get("data_dir") == matrix["data_dir"] and config.get("split_seed") == matrix["split_seed"]
            and config.get("checkpoint_metric") == "val_outcome_bce","Compact BCE/team/minute provenance differs")
        current = (config["input_sha256"],source.read(directory/"vocabulary.json"),source.read(directory/"team_vocabulary.json"))
        provenance = current if provenance is None else provenance
        source.require(current == provenance,"Input sources or player/team vocabularies differ")
        source.require(initial.setdefault(key[1],config["initial_weight_sha256"]) == config["initial_weight_sha256"],
                       "Matched team ablation initializations differ")
        for partition in ("train","dev","test"):
            if partition not in metrics:
                continue
            values = metrics[partition]
            for kind in ("metrics","baseline"):
                _validate_metrics(values[kind],f"{directory}/{partition}/{kind}")
            source.require(values["metrics"]["examples"] == matrix["split_counts"][partition]
                and values["metrics"]["tied_examples"] == 0,"Whole-game counts differ")
            if partition in {"dev","test"}:
                digest = _cohort_fingerprint(directory,partition,values["metrics"]["examples"])
                source.require(cohorts.setdefault(partition,digest) == digest,"Prediction cohorts differ")
        rows.append(dict(directory=directory,config=config,metrics=metrics,experiment=key[0],seed=key[1],
            policy="random_game_permutation",stage="whole_game",diagnostics=source.read(directory/"embedding_diagnostics.json")
            if (directory/"embedding_diagnostics.json").exists() else None,
            team_diagnostics=source.read(directory/"team_diagnostics.json") if (directory/"team_diagnostics.json").exists() else None))
    source.require(seen == expected and len(rows) == matrix["expected_runs"],"Complete all declared compact fits")
    return matrix,rows


def _team_summary(records):
    records = [r for r in records if r is not None]
    if not records:
        return None
    deltas = [r["masked_dev"]["metrics"]["outcome_bce"]-r["original_dev"]["outcome_bce"] for r in records]
    shuffled = [np.mean([s["metrics"]["outcome_bce"]-r["original_dev"]["outcome_bce"] for s in r["shuffled_dev"]]) for r in records]
    return dict(median_norm_mean=float(np.mean([r["median_norm"] for r in records])),
        median_displacement_mean=float(np.mean([r["median_displacement"] for r in records])),
        masked_dev_bce_delta_mean=float(np.mean(deltas)),shuffled_dev_bce_delta_mean=float(np.mean(shuffled)))


def _fmt(value,percent=False):
    return "—" if value is None else f"{100*value:.2f}%" if percent else f"{value:.6f}"


def select(groups):
    requested = min((g for g in groups if g["family"] == "player_team"),
                    key=lambda g:(g["dev_outcome_bce_mean"],g["experiment_name"]))
    control = next(g for g in groups if g["family"] == "player_only" and g["kernel_l2"] == requested["kernel_l2"])
    winner = min(groups,key=lambda g:(g["dev_outcome_bce_mean"],g["experiment_name"]))
    return requested,control,winner


def run(run_root,reference_root=REFERENCE,repeats=1000):
    root = Path(run_root).resolve()
    matrix,rows = discover(root)
    groups = shared._aggregate(rows,tuple(matrix["seeds"]))
    for g in groups:
        matching = [r for r in rows if r["experiment"] == g["experiment_name"]]
        config = matching[0]["config"]
        g.update(parameters=matching[0]["config"]["parameter_count"],
            family="player_only" if config["team_disabled"] else "player_team",
            kernel_l2=config["model_config"]["kernel_l2"],
            train_dev_bce_gap=g["dev_outcome_bce_mean"]-g["train_outcome_bce_mean"],
            team_diagnostics=_team_summary([r["team_diagnostics"] for r in matching]))
    groups.sort(key=lambda g:(list(LABELS).index(g["family"]),g["kernel_l2"]))
    requested,control,winner = select(groups)
    selected_pair = [requested,control]
    index = {(r["experiment"],r["seed"]):r for r in rows}
    before = {s:index[(control["experiment_name"],s)]["directory"] for s in matrix["seeds"]}
    after = {s:index[(requested["experiment_name"],s)]["directory"] for s in matrix["seeds"]}
    for seed in matrix["seeds"]:
        shared._aligned(shared.load_predictions(before[seed],"dev"),shared.load_predictions(after[seed],"dev"))
    comparison = dict(baseline=control["experiment_name"],candidate=requested["experiment_name"],
        kernel_l2=requested["kernel_l2"],selection="requested L2 selected on mean dev BCE; control uses identical L2")
    all_test = all("test" in r["metrics"] for r in rows)
    if all_test:
        comparison["paired_test"] = shared.paired_game_bootstrap(before,after,repeats=repeats)
        comparison["paired_test"]["averaging"] = "mean per-game loss/correctness across fitted seeds; not an ensemble"
    previous = None
    if reference_root is not None and all_test:
        paths = {s:Path(reference_root)/f"seed_{s}" for s in matrix["seeds"]}
        if all((path/"test_predictions.npz").exists() for path in paths.values()):
            measured = [source.read(p/"metrics.json") for p in paths.values()]
            effect = shared.paired_game_bootstrap(paths,after,repeats=repeats)
            effect["averaging"] = "mean per-game loss/correctness across fitted seeds; not an ensemble"
            previous = dict(label="Earlier compact 32D BCE MLP",reference_root=str(reference_root),
                test_bce_mean=float(np.mean([r["test"]["metrics"]["outcome_bce"] for r in measured])),
                test_accuracy_mean=float(np.mean([r["test"]["metrics"]["non_tie_accuracy"] for r in measured])),
                train_bce_mean=float(np.mean([r["train"]["metrics"]["outcome_bce"] for r in measured])),
                dev_bce_mean=float(np.mean([r["dev"]["metrics"]["outcome_bce"] for r in measured])),paired_test=effect)
    summary = dict(run_count=len(rows),test_evaluated_runs=sum("test" in r["metrics"] for r in rows),
        split_counts=matrix["split_counts"],split_seed=matrix["split_seed"],training_seeds=matrix["seeds"],
        selection_metric="mean_dev_outcome_bce",groups=groups,winner=winner,requested=requested,matched_control=control,
        team_comparison=comparison,previous_compact_mlp=previous)
    shared._write(root/"CI.json",summary)
    flattened = [{k:v for k,v in g.items() if k not in {"embedding_diagnostics","team_diagnostics","partition_seed_counts"}} for g in groups]
    with (root/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    figure,axes = plt.subplots(1,3,figsize=(15,4.5))
    for axis,metric,scale,title in ((axes[0],"outcome_bce",1.,"Frozen test BCE"),(axes[1],"non_tie_accuracy",100.,"Test accuracy (%)")):
        for i,g in enumerate(selected_pair):
            if g[f"test_{metric}_mean"] is not None:
                axis.errorbar(i,g[f"test_{metric}_mean"]*scale,yerr=g[f"test_{metric}_std"]*scale,fmt="o",capsize=4)
        axis.set_xticks([0,1],["8D players + 4D teams","Teams disabled"],rotation=10,fontsize=8)
        axis.set_title(title)
        axis.grid(alpha=.2)
    for g in selected_pair:
        for seed in matrix["seeds"]:
            path = index[(g["experiment_name"],seed)]["directory"]/"history.csv"
            if path.exists():
                history = pd.read_csv(path)
                axes[2].plot(history.epoch+1,history.val_outcome_bce,label=f"{g['experiment_name']} s{seed}",alpha=.8)
    axes[2].set(title="Dev BCE curves",xlabel="Epoch",ylabel="BCE")
    if axes[2].lines:
        axes[2].legend(fontsize=6)
    axes[2].grid(alpha=.2)
    figure.suptitle(f"Compact MLP: minute-weighted 8D players, 4D team IDs; dev-selected kernel L2={requested['kernel_l2']:g}")
    figure.text(.5,.015,"Test markers: mean across three fitted seeds; bars: ±1 seed standard deviation, not confidence intervals.",
                ha="center",fontsize=9)
    figure.tight_layout(rect=(0,.055,1,.94))
    figure.savefig(root/"overview.png",dpi=160)
    plt.close(figure)
    cfg = matrix["config"]["model_config"]
    lines = ["# Small whole-game MLP with learned player and team vectors","",
        f"The requested model keeps all 507 fixed player statistics and uses **{cfg['player_embedding_dim']}D global NBA-player vectors + {cfg['team_embedding_dim']}D global NBA-team vectors**. Player inputs also include normalized observed minute share. The shared player MLP is 516→16→8; exact minute-weighted pooling gives an 8D team summary. The club's 4D embedding is appended after pooling. Home/away contexts, their difference and product feed a shared 48→16→8→1 comparison MLP, with learned home bias and sigmoid output.","",
        f"No attention, count heads or point/margin losses are used. The data objective remains binary outcome BCE. Kernel L2 settings are {sorted({g['kernel_l2'] for g in groups})}; identity-table L2 stays at 1e-6, with dropout 0.3. Checkpoints and regularization strength use **dev BCE excluding regularization**. One player ID and one franchise ID are reused across seasons and home/away sides; unseen IDs map to zero. Team identity is learned from training data, not manually assigned a strength score.","",
        "## Matched protocol","",
        f"Fixed shuffled whole-game split seed {matrix['split_seed']}: **{matrix['split_counts']['train']:,} train / {matrix['split_counts']['dev']:,} dev / {matrix['split_counts']['test']:,} test** across six seasons. Training seeds {matrix['seeds']}. {matrix['expected_runs']} fits compare the requested model with an identical architecture trained/evaluated with team IDs zeroed, at each declared kernel penalty. Initial weights match within a seed. Both player and team vocabularies are fitted on train only. Adam 0.001, batch 64, fixed order, maximum 150 epochs, patience 20, min_delta 0.0001. All checkpoints and vocabulary hashes freeze before test outcomes are loaded.","",
        "## Outcomes and generalization gap","",
        "Means ± sample standard deviations across fitted seeds; these are not ensemble scores or confidence intervals. BCE values exclude regularization.","",
        "| Model | Kernel L2 | Parameters | Train BCE | Dev BCE | Dev−train gap | Test BCE | Test accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        lines.append(f"| {LABELS[g['family']]} | {g['kernel_l2']:g} | {g['parameters']:,} | {_fmt(g['train_outcome_bce_mean'])} | {_fmt(g['dev_outcome_bce_mean'])} | {_fmt(g['train_dev_bce_gap'])} | {_fmt(g['test_outcome_bce_mean'])} ± {_fmt(g['test_outcome_bce_std'])} | {_fmt(g['test_non_tie_accuracy_mean'],True)} ± {100*(g['test_non_tie_accuracy_std'] or 0):.2f} pp |")
    lines += ["",f"Mean dev BCE selects **{winner['experiment_name']}** overall. The requested player+team recipe selects **kernel L2={requested['kernel_l2']:g}** on dev. Its team ablation uses the exact same kernel penalty. Test outcomes do not choose the winner. Smaller train/dev gaps alone do not establish improved predictive performance; assess dev/test BCE and the matched control together.","",
        "## Added value of team identity","",
        "Requested player+team model minus the team-disabled control. Whole-game bootstrap intervals condition on these fitted models, averaging per-game loss/correctness across fitted seeds before resampling. They exclude full training/model-selection uncertainty and are not multiplicity-adjusted.",""]
    if "paired_test" in comparison:
        b,a = comparison["paired_test"]["outcome_bce"],comparison["paired_test"]["non_tie_accuracy"]
        lines += [f"- Test BCE change: **{b['delta']:+.6f}**, 95% interval [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}].",
                  f"- Accuracy change: **{100*a['delta']:+.3f} pp**, interval [{100*a['ci95'][0]:+.3f}, {100*a['ci95'][1]:+.3f}] pp."]
    lines += ["","## Team-vector reliance on dev","","| Model | Median team norm | Median team update | Masked team ΔBCE | Shuffled team ΔBCE |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for g in groups:
        d = g["team_diagnostics"]
        if d:
            lines.append(f"| {g['experiment_name']} | {_fmt(d['median_norm_mean'])} | {_fmt(d['median_displacement_mean'])} | {_fmt(d['masked_dev_bce_delta_mean'])} | {_fmt(d['shuffled_dev_bce_delta_mean'])} |")
    lines += ["","Positive perturbation ΔBCE means removing/mismatching team IDs harms the frozen model. These interventions measure predictive reliance, not causal team strength. The disabled control keeps its mapping/table but receives zero team identities throughout."]
    if previous:
        lines += ["","## Earlier compact 32D reference","",
            f"The earlier model averaged {100*previous['test_accuracy_mean']:.2f}% accuracy and {previous['test_bce_mean']:.6f} BCE on these same test games. Its train/dev BCE was {previous['train_bce_mean']:.6f}/{previous['dev_bce_mean']:.6f}. It differs in widths, identity size, regularization/dropout and minute input, so this is a full-recipe comparison; the team-disabled control isolates team identity more directly."]
    lines += ["","## Scope","",
        "All results are retrospective: inputs contain season-final profiles and observed full-game participation/minutes. They do not establish pregame forecasting performance. The same test cohort has been used in earlier exploratory studies. One global team vector spans six seasons and does not model season-specific franchise strength. Minute weighting, zero-minute masks and all 507 columns remain in place.","",
        "[Overview](overview.png) · [Grouped metrics](comparison.csv) · [Paired effects](CI.json)",""]
    (root/"RESULTS.md").write_text("\n".join(lines))
    return summary | dict(results=str(root/"RESULTS.md"),overview=str(root/"overview.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({k:result[k] for k in ("run_count","test_evaluated_runs","results")})


if __name__ == "__main__":
    main()
