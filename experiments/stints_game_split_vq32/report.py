"""Report frozen random-game and chronological-game stint experiments."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce.train import digest, metrics as score_logits, read_json, write_json


POLICIES = ("random_game", "chronological_game")
STAGES = ("continuous", "vq32", "mean", "composition", "team_composition")
POOLING = STAGES[2:]
LABELS = dict(continuous="Continuous MLP (parent)", vq32="VQ32 mean pooling (parent)",
              mean="Mean pooling", composition="Lineup-composition pooling",
              team_composition="Team + lineup-composition pooling", constant="Training-prior constant")
POLICY_LABELS = dict(random_game="Random whole-game split", chronological_game="Chronological whole-game split")
ROOT = Path(__file__).resolve().parent / "outputs/game_split_comparison"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _score(values, count, label):
    require(isinstance(values, dict) and values.get("examples") == count, f"{label}: cohort count differs")
    require(_number(values.get("bce")) and values["bce"] >= 0, f"{label}: invalid BCE")
    accuracy = values.get("decisive_accuracy")
    require(accuracy is None or (_number(accuracy) and 0 <= accuracy <= 1), f"{label}: invalid accuracy")
    return values


def _history(directory, measured):
    frame = pd.read_csv(directory / "history.csv")
    require(set(("epoch", "train_bce", "dev_bce")) <= set(frame), "Missing training-history columns")
    require(len(frame) and np.array_equal(frame.epoch.to_numpy(), np.arange(len(frame)))
            and np.isfinite(frame[["train_bce", "dev_bce"]].to_numpy()).all(), "Invalid training history")
    eligible = frame.loc[frame.checkpoint_eligible.astype(bool)] if "checkpoint_eligible" in frame else frame
    best = measured.get("best_epoch")
    require(isinstance(best, int) and not isinstance(best, bool)
            and best == int(eligible.loc[eligible.dev_bce.idxmin(), "epoch"]),
            "Reported checkpoint is not the best eligible dev epoch")
    selected = frame.loc[frame.epoch.eq(best)].iloc[0]
    for split in ("train", "dev"):
        require(abs(float(selected[f"{split}_bce"]) - measured[split]["model"]["bce"]) < 1e-10,
                "Selected history and measured checkpoint differ")
    return frame


def _verify_predictions(directory, expected_rows=None, expected_target=None):
    with np.load(directory / "test_predictions.npz", allow_pickle=False) as archive:
        key = "logits" if "logits" in archive else "logit"
        rows, target, logits = (archive[name] for name in ("row_indices", "target", key))
    if expected_rows is not None:
        require(np.array_equal(rows, expected_rows) and np.array_equal(target, expected_target),
                "Test rows or targets differ across matched stages")
    return rows, target, score_logits(logits, target)


def _frozen(root, expected):
    lock = read_json(root / "frozen_models.json")
    require(lock.get("all_models_frozen_before_test") is True, "Missing pre-test freeze declaration")
    files = lock.get("files_sha256")
    require(isinstance(files, dict) and bool(files), "Missing frozen file hashes")
    resolved = {}
    for name, expected_hash in files.items():
        path = Path(name)
        path = path if path.is_absolute() else root / path
        require(digest(path) == expected_hash, f"Frozen artifact changed: {path}")
        resolved[path.resolve()] = expected_hash
    require(all((directory / name).resolve() in resolved
                for directory in expected for name in ("best.pt", "config.json")),
            "Every selected checkpoint and configuration must be frozen")
    return lock


def discover(run_root):
    """Validate all declared fits and their saved evaluation evidence."""
    root = Path(run_root).resolve()
    matrix = read_json(root / "matrix.json")
    seeds = matrix["seeds"]
    require(isinstance(seeds, list) and seeds and len(seeds) == len(set(seeds)), "Require distinct fit seeds")
    require(matrix.get("policies", list(POLICIES)) == list(POLICIES), "Require both game-split policies")
    data_root = Path(matrix["data_dir"])
    expected = [root / policy / f"seed_{seed}" / stage
                for policy in POLICIES for seed in seeds for stage in STAGES]
    require(all((directory / "metrics.json").exists() for directory in expected), "Complete every declared fit")
    lock = _frozen(root, expected)
    rows, data_summaries, inputs, initial, representations = [], {}, {}, {}, {}
    for policy in POLICIES:
        for seed in seeds:
            key = (policy, seed)
            data_directory = data_root / policy / f"seed_{seed}"
            data_summary = read_json(data_directory / "summary.json")
            data_summaries[key] = data_summary
            aligned_rows = aligned_target = None
            for stage in STAGES:
                directory = root / policy / f"seed_{seed}" / stage
                config, measured = read_json(directory / "config.json"), read_json(directory / "metrics.json")
                require(config.get("checkpoint_metric") == "dev_bce"
                        and config.get("test_used_during_training") is False, "Unexpected checkpoint-selection protocol")
                require(Path(config["data_dir"]).resolve() == data_directory.resolve(), "Fit references another dataset")
                require(inputs.setdefault(key, config["input_sha256"]) == config["input_sha256"],
                        "Matched stages use different player data or partitions")
                scores = {}
                for split in ("train", "dev", "test"):
                    if split in measured:
                        scores[split] = _score(measured[split]["model"], data_summary["counts"][split]["examples"],
                                               f"{directory}/{split}")
                require("train" in scores and "dev" in scores, "Missing fitted checkpoint scores")
                evaluated = measured.get("test_evaluated")
                require(isinstance(evaluated, bool) and evaluated == ("test" in scores), "Incomplete test status")
                history = _history(directory, measured)
                diagnostics = None
                if stage in POOLING:
                    require(config.get("frozen_player_profiles") is True and config.get("profile_count") == 32
                            and config.get("profile_width") == 32, "Require frozen 32-by-32 player types")
                    for field, values in (("initial_weight_sha256", initial),
                                          ("frozen_representation_sha256", representations)):
                        require(isinstance(config.get(field), str)
                                and values.setdefault(key, config[field]) == config[field],
                                "Pooling variants have different initializations or frozen representations")
                    diagnostics = read_json(directory / "attention_diagnostics.json")
                    require(diagnostics.get("scope") == "dev only" and diagnostics.get("pooling") == stage,
                            "Pooling diagnostics use another scope or mode")
                if stage != "continuous":
                    parent_stage = "continuous" if stage == "vq32" else "vq32"
                    require(config.get("parent_checkpoint_sha256") == digest(directory.parent / parent_stage / "best.pt"),
                            "Parent checkpoint changed")
                if evaluated:
                    observed_rows, observed_target, recomputed = _verify_predictions(directory, aligned_rows, aligned_target)
                    aligned_rows, aligned_target = observed_rows, observed_target
                    require(abs(recomputed["bce"] - scores["test"]["bce"]) < 1e-12
                            and recomputed["decisive_accuracy"] == scores["test"]["decisive_accuracy"],
                            "Saved predictions and test metrics differ")
                rows.append(dict(policy=policy, seed=seed, stage=stage, directory=directory, config=config,
                                 measured=measured, scores=scores, diagnostics=diagnostics, history=history))
    test_count = sum(row["measured"]["test_evaluated"] for row in rows)
    require(test_count in (0, len(rows)), "Finish every frozen test evaluation before reporting")
    return matrix, rows, data_summaries, lock


def _aggregate(rows, seeds):
    groups = []
    for policy in POLICIES:
        for stage in (*STAGES, "constant"):
            selected = [row for row in rows if row["policy"] == policy
                        and row["stage"] == ("continuous" if stage == "constant" else stage)]
            group = dict(policy=policy, stage=stage, seeds=list(seeds),
                         best_epochs=[] if stage == "constant" else [row["measured"]["best_epoch"] for row in selected])
            for split in ("train", "dev", "test"):
                for metric in ("bce", "decisive_accuracy"):
                    values = []
                    for row in selected:
                        if split in row["scores"]:
                            score = row["measured"][split]["constant_baseline"] if stage == "constant" else row["scores"][split]
                            if score[metric] is not None:
                                values.append(score[metric])
                    group[f"{split}_{metric}_mean"] = float(np.mean(values)) if values else None
                    group[f"{split}_{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            group["dev_train_bce_gap"] = group["dev_bce_mean"] - group["train_bce_mean"]
            if stage in POOLING:
                for name in ("type_interaction_norm", "team_bias_norm", "fraction_nonuniform", "mean_max_weight"):
                    group[f"{name}_mean"] = float(np.mean([row["diagnostics"][name] for row in selected]))
            groups.append(group)
    return groups


def _fmt(value, percent=False):
    return "—" if value is None else f"{100 * value:.2f}%" if percent else f"{value:.6f}"


def _mean_sd(group, split, metric):
    mean, sd = group[f"{split}_{metric}_mean"], group[f"{split}_{metric}_std"]
    if mean is None:
        return "—"
    if metric == "decisive_accuracy":
        return f"{100 * mean:.2f}%" + (f" ± {100 * sd:.2f} pp" if sd is not None else "")
    return f"{mean:.6f}" + (f" ± {sd:.6f}" if sd is not None else "")


def _plots(root, matrix, rows):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/stints_game_split_vq32_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    seeds = matrix["seeds"]
    records = {(row["policy"], row["seed"]): row for row in rows if row["stage"] == "team_composition"}
    figure, axes = plt.subplots(2, len(seeds), figsize=(5.2 * len(seeds), 9.0), squeeze=False, sharey=True)
    low = min(row["history"][["train_bce", "dev_bce"]].to_numpy().min() for row in records.values())
    high = max(row["history"][["train_bce", "dev_bce"]].to_numpy().max() for row in records.values())
    padding = max(.0001, .07 * (high - low))
    colors = dict(train="#2563eb", dev="#d97706")
    for r, policy in enumerate(POLICIES):
        for c, seed in enumerate(seeds):
            axis = axes[r, c]
            record = records[(policy, seed)]
            history, best = record["history"], record["measured"]["best_epoch"]
            for split in ("train", "dev"):
                axis.plot(history.epoch, history[f"{split}_bce"], color=colors[split], linewidth=2)
            chosen = history.loc[history.epoch.eq(best), "dev_bce"].iloc[0]
            axis.scatter([best], [chosen], marker="*", s=175, color="#111827", edgecolors="white", zorder=5)
            axis.axhline(history.dev_bce.iloc[0], color=colors["dev"], linestyle=":", alpha=.3)
            axis.set(title=f"Seed {seed} · selected epoch {best}", ylim=(low-padding, high+padding),
                     xlabel="Pooling fine-tuning epoch")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.grid(alpha=.16)
            axis.spines[["top", "right"]].set_visible(False)
            if c == 0:
                axis.set_ylabel(POLICY_LABELS[policy] + "\nBCE", labelpad=10)
    figure.suptitle("Stint loss with whole-game splits", fontsize=20, weight="bold", y=.985)
    figure.legend(handles=[Line2D([0], [0], color=colors["train"], lw=2, label="Train BCE"),
                           Line2D([0], [0], color=colors["dev"], lw=2, label="Dev BCE"),
                           Line2D([0], [0], marker="*", color="none", markerfacecolor="#111827",
                                  markersize=12, label="Selected dev checkpoint")],
                  loc="upper center", bbox_to_anchor=(.5, .945), ncol=3, frameon=False)
    figure.text(.5, .024, "Team + lineup-composition pooling; evaluation BCE excludes L2.\n"
                "Epoch 0 is the newly trained VQ32 parent. Player encoder and codebook stay frozen during pooling.",
                ha="center", fontsize=10, color="#4b5563", linespacing=1.5)
    figure.tight_layout(rect=(0, .085, 1, .90))
    for suffix in ("png", "svg"):
        figure.savefig(root / f"loss_team_specific.{suffix}", dpi=180, facecolor="white")
    plt.close(figure)


def _selection(root, groups):
    document = read_json(root / "dev_selection.json")
    declared = document.get("policies", document)
    winners = {}
    for policy in POLICIES:
        candidates = [group for group in groups if group["policy"] == policy and group["stage"] in POOLING]
        winner = min(candidates, key=lambda group: (group["dev_bce_mean"], group["stage"]))["stage"]
        saved = declared[policy]
        saved = saved if isinstance(saved, str) else saved.get("selected_stage", saved.get("winner", saved.get("selected_pooling", saved.get("selected"))))
        require(saved == winner, "Pre-test dev selection and reported mean dev BCE differ")
        winners[policy] = winner
    return winners


def run(run_root=ROOT):
    root = Path(run_root).resolve()
    matrix, rows, data, lock = discover(root)
    groups = _aggregate(rows, matrix["seeds"])
    winners = _selection(root, groups)
    index = {(group["policy"], group["stage"]): group for group in groups}
    fit_rows = [dict(policy=row["policy"], seed=row["seed"], stage=row["stage"],
                     best_epoch=row["measured"]["best_epoch"], last_epoch=row["measured"]["last_epoch"],
                     train_bce=row["scores"]["train"]["bce"], dev_bce=row["scores"]["dev"]["bce"],
                     test_bce=row["scores"].get("test", {}).get("bce"),
                     test_decisive_accuracy=row["scores"].get("test", {}).get("decisive_accuracy")) for row in rows]
    summary = dict(run_count=len(rows), test_evaluated_runs=sum(row["measured"]["test_evaluated"] for row in rows),
                   selection_metric="mean dev BCE among final pooling recipes", winners=winners,
                   profile_count=32, profile_width=32, feature_count=507,
                   feature_timing="previous_season_regular_season", groups=groups, fits=fit_rows,
                   data={f"{policy}/seed_{seed}": values for (policy, seed), values in data.items()},
                   results=str(root / "RESULTS.md"), loss_plot=str(root / "loss_team_specific.png"))
    _plots(root, matrix, rows)
    fields = list(dict.fromkeys(key for group in groups for key in group if key not in ("seeds", "best_epochs")))
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(groups)
    with (root / "per_fit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fit_rows[0]))
        writer.writeheader()
        writer.writerows(fit_rows)
    write_json(root / "summary.json", summary)
    lines = ["# Stint models with random and chronological whole-game splits", "",
             "Both policies keep every game wholly within one partition. The exact same **120,086 unfiltered stints from 3,930 games**, "
             "covering **2023–24 through 2025–26**, are used. This is the current three-season profile-study cohort, not the earlier six-season cohort.", "",
             "Each player uses **507 previous-season Regular Season statistics**. Missing prior profiles remain included with the presence flag "
             "and training-fitted imputation. Clipping, imputation, scaling, the continuous player encoder, and the VQ32 codebook are refitted "
             "for each new training partition; no former shuffled-split checkpoint is reused.", "",
             "The target is stint home outcome credit: win=1, tie=0.5, loss=0. Equal-stint BCE includes ties; accuracy includes decisive stints only. "
             "No duration filter, duration weighting, or starting score/clock input is added.", "",
             "## Selected pooling recipes", "",
             "Selection uses mean dev BCE across seeds among **mean, composition, and team + composition** pooling. "
             f"The continuous MLP and VQ32 parents are diagnostics. All {len(rows)} checkpoints and configurations were frozen before any final test evaluation.", "",
             "| Split | Dev-selected pooling | Dev BCE | Test BCE | Decisive test accuracy |", "| --- | --- | ---: | ---: | ---: |"]
    for policy in POLICIES:
        group = index[(policy, winners[policy])]
        lines.append(f"| {POLICY_LABELS[policy]} | {LABELS[winners[policy]]} | {_mean_sd(group,'dev','bce')} | "
                     f"{_mean_sd(group,'test','bce')} | {_mean_sd(group,'test','decisive_accuracy')} |")
    lines += ["", f"Values are means ± sample standard deviations across {len(matrix['seeds'])} fitted seeds, not confidence intervals. "
              "Chronological seeds share exactly the same game boundaries and vary model initialization/batch order; random-game seeds also vary partitions. "
              "The two policies have different held-out games, so their score differences are descriptive, not paired comparisons on identical outcomes.", "",
              "## All stages and constant reference", "", "| Split | Stage | Train BCE | Dev BCE | Dev − train BCE | Test BCE | Decisive test accuracy |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        lines.append(f"| {POLICY_LABELS[group['policy']]} | {LABELS[group['stage']]} | {_fmt(group['train_bce_mean'])} | "
                     f"{_mean_sd(group,'dev','bce')} | {group['dev_train_bce_gap']:+.6f} | {_mean_sd(group,'test','bce')} | "
                     f"{_mean_sd(group,'test','decisive_accuracy')} |")
    lines += ["", "The constant predicts each training partition's mean outcome credit. Its accuracy can be materially above 50% when home wins "
              "are more frequent. Lowest observed test values do not alter the frozen dev selection.", "", "## Game partitions and prior-profile coverage", "",
              "| Split policy | Seed | Partition | Games | Stints | First game | Last game | Missing prior-profile player slots |",
              "| --- | ---: | --- | ---: | ---: | --- | --- | ---: |"]
    for (policy, seed), values in data.items():
        for split in ("train", "dev", "test"):
            count = values["counts"][split]
            lines.append(f"| {POLICY_LABELS[policy]} | {seed} | {split} | {count['games']:,} | {count['examples']:,} | "
                         f"{str(count['date_min'])[:10]} | {str(count['date_max'])[:10]} | {_fmt(count.get('missing_profile_fraction'),True)} |")
    lines += ["", "Chronological boundaries keep entire dates together: all training dates precede all dev dates, which precede all test dates. "
              "Random games can share dates across partitions, but no game crosses a boundary.", "", "## Checkpoint selection and learned pooling", "",
              "| Split | Seed | Stage | Selected epoch | Last epoch | A norm | Team-type B norm | Nonuniform dev lineups |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        diag = row["diagnostics"] or {}
        lines.append(f"| {POLICY_LABELS[row['policy']]} | {row['seed']} | {row['stage']} | {row['measured']['best_epoch']} | "
                     f"{row['measured']['last_epoch']} | {_fmt(diag.get('type_interaction_norm'))} | {_fmt(diag.get('team_bias_norm'))} | "
                     f"{_fmt(diag.get('fraction_nonuniform'),True)} |")
    lines += ["", "A and B diagnostics use dev inputs only. Epoch zero for a pooling fit is the newly trained VQ32 parent with equal weights; "
              "it is not a randomly initialized full model. A selected uniform checkpoint does not mean later optimization never changed its weights.", "",
              "![Team-specific pooling train and dev BCE](loss_team_specific.png)", "",
              "## Interpretation limits", "",
              "Chronology tests transfer from earlier to later games, including roster and season shifts. Previous-season profiles remove the former "
              "same-season aggregate look-ahead but can be stale or missing for rookies. The model remains conditional on supplied on-court lineups. "
              "The random arm remains retrospective: later training games and their prior-season aggregates can include information from earlier held-out games; "
              "only the chronological arm enforces forward fitting. "
              "More honest partitioning is not expected to improve accuracy automatically. These data and model families have been explored before; "
              "this comparison is not an untouched external validation set.", "",
              "[Grouped metrics](comparison.csv) · [Per-fit metrics](per_fit.csv) · [Machine-readable results](summary.json) · "
              "[Vector loss plot](loss_team_specific.svg)", ""]
    (root / "RESULTS.md").write_text("\n".join(lines))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT)
    result = run(parser.parse_args().run_root)
    print({key: result[key] for key in ("run_count", "test_evaluated_runs", "winners", "results")})
