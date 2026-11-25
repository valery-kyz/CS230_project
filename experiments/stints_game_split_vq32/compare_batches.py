"""Compare frozen 256- and 1,024-stint minibatch recipes on identical splits."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np

from . import report
from experiments.stints_unfiltered_bce.train import read_json, write_json


HERE = Path(__file__).resolve().parent
BASELINE = HERE/"outputs/game_split_comparison"
LARGER = HERE/"outputs/game_split_batch1024"
OUTPUT = HERE/"outputs/batch256_vs1024"
BATCHES = (256,1024)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def without_batch(config):
    return {key:value for key,value in config.items() if key != "batch_size"}


def model_configuration(record):
    # The continuous trainer nests this in training; VQ/pooling store it at top level.
    value = record.get("model_config",record["training"].get("model_config"))
    require(isinstance(value,dict) and bool(value), "Missing recorded model dimensions")
    return value


def validate_matrices(left, right):
    """A changed seed, partition, feature recipe or optimizer invalidates pairing."""
    require(left["config"].get("batch_size") == BATCHES[0] and
            right["config"].get("batch_size") == BATCHES[1], "Expected batch sizes 256 and 1024")
    require(without_batch(left["config"]) == without_batch(right["config"]),
            "Training settings differ beyond batch size")
    for key in ("policies","seeds","stages","data_dir","data_sha256","code_sha256","split_unit",
                "feature_timing","profile_count","profile_width","source_stints","games"):
        require(left.get(key) == right.get(key), f"Batch experiments differ in {key}")
    require(left.get("policies") == list(report.POLICIES) and left.get("stages") == list(report.STAGES),
            "Expected both whole-game policies and all five model stages")


def assert_test_alignment(left, right):
    with np.load(Path(left)/"test_predictions.npz",allow_pickle=False) as first:
        with np.load(Path(right)/"test_predictions.npz",allow_pickle=False) as second:
            require(np.array_equal(first["row_indices"],second["row_indices"]) and
                    np.array_equal(first["target"],second["target"]),
                    "Paired minibatch fits have different test rows or targets")


def fit_record(row, summary, batch):
    history = row["history"]
    train_count = summary["counts"]["train"]["examples"]
    steps_per_epoch = math.ceil(train_count/batch)
    require("optimizer_steps" in history and
            np.array_equal(history.optimizer_steps.to_numpy(),history.epoch.to_numpy()*steps_per_epoch),
            "History optimizer steps disagree with the batch size and training cohort")
    best = row["measured"]["best_epoch"]
    selected = history.loc[history.epoch.eq(best)].iloc[0]
    measured = row["scores"]
    diagnostics = row["diagnostics"] or {}
    return dict(policy=row["policy"],seed=row["seed"],stage=row["stage"],batch_size=batch,
        train_examples=train_count,updates_per_epoch=steps_per_epoch,best_epoch=best,
        selected_optimizer_steps=int(selected.optimizer_steps),last_epoch=int(history.epoch.iloc[-1]),
        last_optimizer_steps=int(history.optimizer_steps.iloc[-1]),
        train_bce=measured["train"]["bce"],dev_bce=measured["dev"]["bce"],
        test_bce=measured.get("test",{}).get("bce"),
        test_decisive_accuracy=measured.get("test",{}).get("decisive_accuracy"),
        type_interaction_norm=diagnostics.get("type_interaction_norm"),
        team_bias_norm=diagnostics.get("team_bias_norm"),
        fraction_nonuniform=diagnostics.get("fraction_nonuniform"))


def _collect(discoveries):
    fitted, records = {}, []
    for batch,(matrix,rows,data,_) in discoveries.items():
        for row in rows:
            key = (row["policy"],row["seed"],row["stage"])
            fitted[(batch,*key)] = row
            records.append(fit_record(row,data[key[:2]],batch))
    lookup = {(item["batch_size"],item["policy"],item["seed"],item["stage"]):item for item in records}
    for item in records:
        ancestors = ("continuous",) if item["stage"] == "continuous" else (
            ("continuous","vq32") if item["stage"] == "vq32" else ("continuous","vq32",item["stage"]))
        chain = [lookup[(item["batch_size"],item["policy"],item["seed"],stage)] for stage in ancestors]
        item["selected_path_optimizer_steps"] = sum(stage["selected_optimizer_steps"] for stage in chain)
        item["training_path_optimizer_steps"] = sum(stage["last_optimizer_steps"] for stage in chain)
    for policy in report.POLICIES:
        for seed in discoveries[BATCHES[0]][0]["seeds"]:
            for stage in report.STAGES:
                first,second = [fitted[(batch,policy,seed,stage)] for batch in BATCHES]
                require(without_batch(first["config"]["training"]) == without_batch(second["config"]["training"]),
                        "Matched per-stage settings differ beyond batch size")
                require(model_configuration(first["config"]) == model_configuration(second["config"]) and
                        first["config"]["input_sha256"] == second["config"]["input_sha256"],
                        "Matched per-stage model or prepared inputs differ")
                require(first["measured"]["test_evaluated"] == second["measured"]["test_evaluated"],
                        "Complete both batch experiments before comparing test scores")
                if first["measured"]["test_evaluated"]:
                    assert_test_alignment(first["directory"],second["directory"])
    return records, fitted


def _groups(records):
    result = []
    for policy in report.POLICIES:
        for stage in report.STAGES:
            for batch in BATCHES:
                fits = [item for item in records if (item["policy"],item["stage"],item["batch_size"]) == (policy,stage,batch)]
                values = dict(policy=policy,stage=stage,batch_size=batch,seeds=[item["seed"] for item in fits],
                    best_epochs=[item["best_epoch"] for item in fits],
                    selected_optimizer_steps=[item["selected_optimizer_steps"] for item in fits],
                    last_optimizer_steps=[item["last_optimizer_steps"] for item in fits])
                for name in ("train_bce","dev_bce","test_bce","test_decisive_accuracy","best_epoch",
                             "selected_optimizer_steps","last_optimizer_steps","selected_path_optimizer_steps",
                             "training_path_optimizer_steps","fraction_nonuniform","type_interaction_norm","team_bias_norm"):
                    observations = [item[name] for item in fits if item.get(name) is not None]
                    values[f"{name}_mean"] = float(np.mean(observations)) if observations else None
                    values[f"{name}_std"] = float(np.std(observations,ddof=1)) if len(observations)>1 else None
                result.append(values)
    return result


def _plots(output, matrices, fitted):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/stints_batch_comparison_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    seeds = matrices[BATCHES[0]]["seeds"]
    records = {key:value for key,value in fitted.items() if key[-1] == "team_composition"}
    low = min(row["history"][["train_bce","dev_bce"]].to_numpy().min() for row in records.values())
    high = max(row["history"][["train_bce","dev_bce"]].to_numpy().max() for row in records.values())
    padding = max(.0001,.07*(high-low))
    colors = {256:"#2563eb",1024:"#c2410c"}
    for field,name,label in (("epoch","loss_by_epoch","Pooling fine-tuning epoch"),
                             ("optimizer_steps","loss_by_steps","Pooling optimizer updates")):
        fig,axes = plt.subplots(2,len(seeds),figsize=(5.2*len(seeds),8.6),squeeze=False,sharey=True)
        for r,policy in enumerate(report.POLICIES):
            for c,seed in enumerate(seeds):
                ax = axes[r,c]
                for batch in BATCHES:
                    row = records[(batch,policy,seed,"team_composition")]
                    history = row["history"]
                    for split in ("train","dev"):
                        ax.plot(history[field],history[f"{split}_bce"],color=colors[batch],
                            linestyle="--" if split=="train" else "-",alpha=.65 if split=="train" else 1,
                            linewidth=1.7 if split=="train" else 2.1)
                    selected = history.loc[history.epoch.eq(row["measured"]["best_epoch"])].iloc[0]
                    ax.scatter([selected[field]],[selected.dev_bce],marker="*",s=125,color=colors[batch],
                        edgecolors="white",linewidths=.7,zorder=5)
                ax.set(title=f"Seed {seed}",xlabel=label,ylim=(low-padding,high+padding))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
                ax.ticklabel_format(axis="y",style="plain",useOffset=False)
                ax.spines[["top","right"]].set_visible(False)
                ax.grid(alpha=.17)
                if c==0:
                    ax.set_ylabel(report.POLICY_LABELS[policy]+"\nBCE")
        fig.suptitle("Minibatch size: 256 versus 1,024",fontsize=20,weight="bold",y=.985)
        handles = [Line2D([0],[0],color=colors[batch],lw=2,label=f"Batch {batch:,}") for batch in BATCHES]
        handles += [Line2D([0],[0],color="#4b5563",lw=2,label="Dev BCE"),
                    Line2D([0],[0],color="#4b5563",linestyle="--",lw=2,label="Train BCE"),
                    Line2D([0],[0],color="none",marker="*",markerfacecolor="#4b5563",markersize=11,label="Selected dev epoch")]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.945),ncol=5,frameon=False)
        fig.text(.5,.022,"Team + composition pooling; each batch starts from its own freshly trained VQ32 parent.\n"
                 "Steps are local to this stage. Evaluation BCE excludes L2 and auxiliary VQ losses.",
                 ha="center",fontsize=10,color="#4b5563",linespacing=1.5)
        fig.tight_layout(rect=(0,.085,1,.90))
        for suffix in ("png","svg"):
            fig.savefig(output/f"{name}.{suffix}",dpi=180,facecolor="white")
        plt.close(fig)


def _fmt(value, accuracy=False):
    return "—" if value is None else f"{100*value:.2f}%" if accuracy else f"{value:.6f}"


def run(baseline=BASELINE, larger=LARGER, output_dir=OUTPUT):
    roots = {batch:Path(path).resolve() for batch,path in zip(BATCHES,(baseline,larger))}
    output = Path(output_dir).resolve()
    require(all(output!=path and not output.is_relative_to(path) and not path.is_relative_to(output) for path in roots.values()),
            "Comparison output must be separate from frozen batch experiments")
    discoveries = {batch:report.discover(root) for batch,root in roots.items()}
    matrices = {batch:values[0] for batch,values in discoveries.items()}
    validate_matrices(matrices[BATCHES[0]],matrices[BATCHES[1]])
    for name,expected in matrices[BATCHES[0]].get("code_sha256",{}).items():
        require(report.digest(Path(name)) == expected, "Frozen training or data-verification source changed")
    records,fitted = _collect(discoveries)
    groups = _groups(records)
    index = {(item["batch_size"],item["policy"],item["stage"]):item for item in groups}
    selected = []
    for batch,(matrix,rows,_,_) in discoveries.items():
        own_groups = report._aggregate(rows,matrix["seeds"])
        winners = report._selection(roots[batch],own_groups)
        for policy,stage in winners.items():
            selected.append(index[(batch,policy,stage)] | dict(selected_pooling=stage))
    paired = []
    for policy in report.POLICIES:
        for stage in report.STAGES:
            first,second = [index[(batch,policy,stage)] for batch in BATCHES]
            delta = dict(policy=policy,stage=stage,
                dev_bce_delta_1024_minus_256=second["dev_bce_mean"]-first["dev_bce_mean"],
                test_bce_delta_1024_minus_256=None if first["test_bce_mean"] is None else second["test_bce_mean"]-first["test_bce_mean"],
                test_accuracy_delta_percentage_points=None if first["test_decisive_accuracy_mean"] is None else
                    100*(second["test_decisive_accuracy_mean"]-first["test_decisive_accuracy_mean"]))
            paired.append(delta)
    summary = dict(batches=list(BATCHES),seeds=matrices[BATCHES[0]]["seeds"],
        roots={str(key):str(value) for key,value in roots.items()},same_prepared_data=True,
        training_settings_differ_only_in_batch_size=True,selection="own mean dev BCE among final pooling recipes",
        comparison_is_exploratory=True,groups=groups,selected=selected,paired_stage_deltas=paired,fits=records)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"summary.json",summary)
    for name,values in (("comparison.csv",groups),("per_fit.csv",records),("paired_deltas.csv",paired)):
        fields = [key for key,value in values[0].items() if not isinstance(value,(list,dict))]
        with (output/name).open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(values)
    _plots(output,matrices,fitted)
    lines = ["# Minibatch comparison: 256 versus 1,024", "",
        "Both experiments use the exact same prepared **120,086 unfiltered stints / 3,930 games**, 507 previous-season Regular Season "
        "features, 32 learned 32D player profiles, whole-game partitions and seeds. Every continuous encoder → VQ32 → pooling chain is freshly trained. "
        "Learning rate remains **0.001**, with at most **100 epochs**, patience **12**, and min_delta **0.0001**. "
        "The only changed training setting is minibatch size. Frozen data, configurations, checkpoints and test predictions are verified before comparison.", "",
        "## Each recipe's dev-selected pooling", "",
        "Pooling is selected separately within each batch experiment using mean dev BCE across seeds. No test score chooses the pooling or batch size.", "",
        "| Split | Batch | Dev-selected pooling | Dev BCE | Test BCE | Decisive test accuracy |",
        "| --- | ---: | --- | ---: | ---: | ---: |"]
    for policy in report.POLICIES:
        for item in sorted((item for item in selected if item["policy"]==policy),key=lambda item:item["batch_size"]):
            lines.append(f"| {report.POLICY_LABELS[policy]} | {item['batch_size']:,} | {report.LABELS[item['stage']]} | "
                f"{_fmt(item['dev_bce_mean'])} | {_fmt(item['test_bce_mean'])} | {_fmt(item['test_decisive_accuracy_mean'],True)} |")
    lines += ["", "Metrics are means across three fitted seeds. Accuracy excludes tied stints; BCE includes win=1, tie=0.5, loss=0. "
        "Within a policy and seed, the held-out rows and targets match across batches. Chronological seeds share one held-out time period; random-game seeds also vary partitions.", "",
        "## Matched-stage changes", "", "Deltas below are **1,024 minus 256**: negative BCE is better; positive accuracy change is better.", "",
        "| Split | Stage | Dev BCE change | Test BCE change | Accuracy change (pp) |", "| --- | --- | ---: | ---: | ---: |"]
    for item in paired:
        test_delta = "—" if item["test_bce_delta_1024_minus_256"] is None else f"{item['test_bce_delta_1024_minus_256']:+.6f}"
        accuracy_delta = "—" if item["test_accuracy_delta_percentage_points"] is None else f"{item['test_accuracy_delta_percentage_points']:+.3f}"
        lines.append(f"| {report.POLICY_LABELS[item['policy']]} | {report.LABELS[item['stage']]} | "
            f"{item['dev_bce_delta_1024_minus_256']:+.6f} | {test_delta} | {accuracy_delta} |")
    lines += ["", "## Optimizer updates and early stopping", "",
        "A larger batch gives approximately four times fewer optimizer updates per epoch. On random-game seed 42, this is **329 versus 83**; "
        "on the chronological split, **323 versus 81**. The epoch limit, dev-evaluation frequency and patience remain fixed in epochs. "
        "Consequently this is **not a matched-update-budget experiment**. Slower dev deterioration by epoch alone does not establish improved generalization, "
        "and early stopping can stop a large-batch fit after fewer updates. Larger batches also apply the coupled Adam L2 update fewer times per epoch.", "",
        "| Split | Seed | Stage | Batch | Selected epoch | Selected updates | Last epoch | Last updates | Selected parent + own updates |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in records:
        lines.append(f"| {report.POLICY_LABELS[item['policy']]} | {item['seed']} | {item['stage']} | {item['batch_size']:,} | "
            f"{item['best_epoch']} | {item['selected_optimizer_steps']:,} | {item['last_epoch']} | {item['last_optimizer_steps']:,} | "
            f"{item['selected_path_optimizer_steps']:,} |")
    lines += ["", "Selected parent + own updates sums the selected continuous and VQ checkpoints, plus the pooling checkpoint where applicable. "
        "It excludes discarded steps after those checkpoints. The two pooling fits start from independently trained parent representations, "
        "so their initial pooling losses need not coincide.", "", "## Learning curves", "",
        "![Train and dev loss by epoch](loss_by_epoch.png)", "", "![Train and dev loss by optimizer updates](loss_by_steps.png)", "",
        "These plots show the same team + composition pooling stage under both batches, independently of which pooling recipe wins dev selection. "
        "Dashed lines are training BCE, solid lines are dev BCE, and stars mark each fit's selected dev checkpoint.", "",
        "## Interpretation", "",
        "The previous whole-game models beat the training-prior constant by roughly three accuracy points, so the inputs contain some useful signal. "
        "That does not establish strong or causal lineup interactions. Improvement from quantization and learned pooling must be assessed against the simpler "
        "continuous and mean-pooling controls, rather than against chance alone. A larger batch can alter optimization but cannot create absent contextual information.", "",
        "The random-game arm remains retrospective because training can include dates later than held-out games. The chronological arm enforces forward fitting. "
        "This is an exploratory comparison on already studied model families and cohorts; seed standard deviations are not confidence intervals.", "",
        "[Grouped metrics](comparison.csv) · [Per-fit update counts](per_fit.csv) · [Paired stage changes](paired_deltas.csv) · "
        "[Machine-readable summary](summary.json)", ""]
    (output/"RESULTS.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=BASELINE)
    parser.add_argument("--larger",type=Path,default=LARGER)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    args = parser.parse_args()
    summary = run(args.baseline,args.larger,args.output_dir)
    print(dict(batches=summary["batches"],fits=len(summary["fits"]),results=str(args.output_dir/"RESULTS.md")))


if __name__ == "__main__":
    main()
