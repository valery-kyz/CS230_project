"""Compare global and season-specific team embeddings on identical whole games."""
import argparse
import csv
from numbers import Integral
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole_game_team_season_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data as source
from experiments.stints_model_improvements import report as shared
from experiments.stints_outcome_labels.report import _validate_metrics, _cohort_fingerprint


LABELS = dict(global_team="One vector per franchise", team_season="One vector per franchise-season")
SCOPES = dict(global_team="global", team_season="season")
COMPONENTS = {"player_embeddings", "player_encoder", "outcome_head", "home_logit"}


def _validate_team_vocabulary(vocabulary, scope):
    if scope == "global":
        return source.validate_vocabulary(vocabulary)
    source.require(isinstance(vocabulary, dict) and bool(vocabulary), "Missing team-season vocabulary")
    for key, index in vocabulary.items():
        match = re.fullmatch(r"([0-9]{4})-([0-9]{2})\|([1-9][0-9]*)", key) if isinstance(key, str) else None
        source.require(match is not None, "Team-season keys must be canonical season|NBA-ID pairs")
        year, suffix, team = (int(value) for value in match.groups())
        source.require((year+1) % 100 == suffix and 0 < team < 2**53
                       and isinstance(index, Integral) and not isinstance(index, bool) and index > 0,
                       "Invalid team-season vocabulary entry")
    source.require(set(vocabulary.values()) == set(range(1, len(vocabulary)+1)),
                   "Team-season indices must be unique and contiguous from one")
    return vocabulary


def discover(run_root):
    root = Path(run_root).resolve()
    matrix = source.read(root/"matrix.json")
    specs = {spec["experiment_name"]: spec for spec in matrix["specifications"]}
    source.require(set(specs) == set(SCOPES) and len(matrix["specifications"]) == len(SCOPES)
                   and all(specs[name].get("team_scope") == scope for name, scope in SCOPES.items()),
                   "Declare the global and team-season families exactly once")
    seeds = matrix["seeds"]
    source.require(isinstance(seeds, list) and bool(seeds) and seeds == sorted(set(seeds))
                   and all(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 for seed in seeds),
                   "Require distinct sorted initialization seeds")
    expected = {(name, seed) for name in specs for seed in seeds}
    source.require(matrix["expected_runs"] == len(expected), "Declared fit count differs")
    rows, seen, shared_initial, cohorts, baselines = [], set(), {}, {}, {}
    team_vocabularies, parameter_counts = {}, {}
    provenance = None
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        directory = path.parent
        config, metrics = source.read(directory/"config.json"), source.read(path)
        key = config.get("experiment_name"), config.get("seed")
        source.require(key in expected and key not in seen, "Unexpected or duplicate team-scope run")
        seen.add(key)
        scope = SCOPES[key[0]]
        expected_config = matrix["config"] | dict(experiment_name=key[0], seed=key[1], team_disabled=False, team_scope=scope)
        source.require(all(config.get(field) == value for field, value in expected_config.items())
            and config.get("team_scope") == scope
            and config.get("loss") == "binary_crossentropy" and config.get("auxiliary_losses") == []
            and config.get("sample_unit") == "game" and config.get("minute_share_input") is True
            and config.get("data_dir") == matrix["data_dir"] and config.get("split_seed") == matrix["split_seed"]
            and config.get("checkpoint_metric") == "val_outcome_bce"
            and config.get("test_used_during_training") is False
            and isinstance(config.get("team_training_audit_sha256"), str)
            and bool(config["team_training_audit_sha256"]),
            "Team-scope/BCE/minute/configuration provenance differs")
        player_vocabulary = source.validate_vocabulary(source.read(directory/"vocabulary.json"))
        current = config["input_sha256"], player_vocabulary, config.get("team_training_audit_sha256")
        provenance = current if provenance is None else provenance
        source.require(current == provenance, "Input sources or global player vocabularies differ")
        vocabulary = _validate_team_vocabulary(source.read(directory/"team_vocabulary.json"), scope)
        source.require(config.get("team_vocabulary_size") == len(vocabulary), "Team vocabulary size differs")
        source.require(team_vocabularies.setdefault(scope, vocabulary) == vocabulary,
                       "Team vocabulary differs within a scope")
        initial = config.get("initial_components")
        source.require(isinstance(initial, dict) and set(initial) == COMPONENTS
                       and all(isinstance(value, str) and bool(value) for value in initial.values())
                       and shared_initial.setdefault(key[1], initial) == initial,
                       "Shared player/encoder/head/home-bias initializations differ")
        count = config.get("parameter_count")
        source.require(isinstance(count, int) and not isinstance(count, bool) and count > 0
                       and parameter_counts.setdefault(scope, count) == count,
                       "Parameter count differs within a scope")
        source.require("train" in metrics and "dev" in metrics
                       and isinstance(metrics.get("test_evaluated"), bool)
                       and metrics["test_evaluated"] == ("test" in metrics), "Incomplete team-scope metrics")
        for partition in ("train", "dev", "test"):
            if partition not in metrics:
                continue
            values = metrics[partition]
            for kind in ("metrics", "baseline"):
                _validate_metrics(values[kind], f"{directory}/{partition}/{kind}")
            source.require(values["metrics"]["examples"] == matrix["split_counts"][partition]
                           and values["metrics"]["tied_examples"] == 0, "Whole-game cohort counts differ")
            source.require(baselines.setdefault(partition, values["baseline"]) == values["baseline"],
                           "Training-prior baselines differ")
            if partition in {"dev", "test"}:
                digest = _cohort_fingerprint(directory, partition, values["metrics"]["examples"])
                source.require(cohorts.setdefault(partition, digest) == digest, "Prediction cohorts differ")
        rows.append(dict(directory=directory, config=config, metrics=metrics, experiment=key[0], seed=key[1],
            policy="random_game_permutation", stage="whole_game",
            diagnostics=source.read(directory/"embedding_diagnostics.json")
                if (directory/"embedding_diagnostics.json").exists() else None,
            team_diagnostics=source.read(directory/"team_diagnostics.json")
                if (directory/"team_diagnostics.json").exists() else None))
    source.require(seen == expected, "Complete every declared global/team-season fit")
    evaluated = sum("test" in row["metrics"] for row in rows)
    source.require(evaluated in (0, len(rows)), "Complete test evaluation for all frozen team-scope fits")
    return matrix, rows


def _mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _team_summary(records):
    records = [record for record in records if record is not None]
    if not records:
        return None
    result = dict(seeds_available=len(records))
    for field in ("median_norm", "initial_median_norm", "median_displacement"):
        result[field+"_mean"] = _mean([record.get(field) for record in records])
    result["masked_dev_bce_delta_mean"] = _mean([
        record["masked_dev"]["metrics"]["outcome_bce"]-record["original_dev"]["outcome_bce"] for record in records])
    result["shuffled_dev_bce_delta_mean"] = _mean([_mean([
        sample["metrics"]["outcome_bce"]-record["original_dev"]["outcome_bce"]
        for sample in record.get("shuffled_dev", [])]) for record in records])
    for field in ("mean_absolute_score_change", "decision_flip_fraction"):
        result["masked_dev_"+field+"_mean"] = _mean([record["masked_dev"].get(field) for record in records])
    return result


def _fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{100*value:.2f}%" if percent else f"{value:.6f}"


def select(groups):
    """Choose the recipe on dev BCE regardless of its observed test results."""
    return min(groups, key=lambda group: (group["dev_outcome_bce_mean"], group["experiment_name"]))


def run(run_root, *, repeats=1000):
    root = Path(run_root).resolve()
    matrix, rows = discover(root)
    groups = shared._aggregate(rows, tuple(matrix["seeds"]))
    for group in groups:
        matching = [row for row in rows if row["experiment"] == group["experiment_name"]]
        group.update(team_scope=matching[0]["config"]["team_scope"],
            parameters=matching[0]["config"]["parameter_count"],
            known_team_vectors=len(source.read(matching[0]["directory"]/"team_vocabulary.json")),
            train_dev_bce_gap=group["dev_outcome_bce_mean"]-group["train_outcome_bce_mean"],
            team_diagnostics=_team_summary([row["team_diagnostics"] for row in matching]))
    groups.sort(key=lambda group: list(LABELS).index(group["experiment_name"]))
    winner = select(groups)
    index = {(row["experiment"], row["seed"]): row for row in rows}
    before = {seed: index[("global_team", seed)]["directory"] for seed in matrix["seeds"]}
    after = {seed: index[("team_season", seed)]["directory"] for seed in matrix["seeds"]}
    for seed in matrix["seeds"]:
        shared._aligned(shared.load_predictions(before[seed], "dev"), shared.load_predictions(after[seed], "dev"))
    all_test = all("test" in row["metrics"] for row in rows)
    by_name = {group["experiment_name"]: group for group in groups}
    comparison = dict(baseline="global_team", candidate="team_season",
        delta_definition="team-season minus global; negative BCE and positive accuracy are better",
        dev_bce_delta=by_name["team_season"]["dev_outcome_bce_mean"]-by_name["global_team"]["dev_outcome_bce_mean"],
        selection="mean dev BCE across identical initialization seeds; test does not select the recipe")
    if all_test:
        comparison["paired_test"] = shared.paired_game_bootstrap(before, after, repeats=repeats)
        comparison["paired_test"]["averaging"] = "mean per-game loss/correctness across fitted seeds; not an ensemble"
    summary = dict(run_count=len(rows), test_evaluated_runs=sum("test" in row["metrics"] for row in rows),
        split_counts=matrix["split_counts"], split_seed=matrix["split_seed"], training_seeds=matrix["seeds"],
        selection_metric="mean_dev_outcome_bce", groups=groups, winner=winner,
        requested=by_name["team_season"], matched_control=by_name["global_team"], comparison=comparison)
    shared._write(root/"CI.json", summary)
    flattened = [{key: value for key, value in group.items()
                  if key not in {"embedding_diagnostics", "team_diagnostics", "partition_seed_counts"}} for group in groups]
    with (root/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    _plot(root, matrix, groups, index, all_test)
    _markdown(root, matrix, groups, winner, comparison)
    return summary | dict(results=str(root/"RESULTS.md"), overview=str(root/"overview.png"))


def _plot(root, matrix, groups, index, all_test):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    partition = "test" if all_test else "dev"
    colors = dict(global_team="#2563eb", team_season="#7c3aed")
    for axis, metric, scale, title in ((axes[0], "outcome_bce", 1., f"{partition.title()} BCE"),
                                     (axes[1], "non_tie_accuracy", 100., f"{partition.title()} accuracy (%)")):
        for i, group in enumerate(groups):
            axis.errorbar(i, group[f"{partition}_{metric}_mean"]*scale,
                yerr=group[f"{partition}_{metric}_std"]*scale, fmt="o", capsize=4,
                color=colors[group["experiment_name"]])
        axis.set_xticks([0, 1], ["Global franchise", "Franchise-season"], fontsize=9)
        axis.set_title(title)
        axis.grid(alpha=.2)
    styles = ("-", "--", ":")
    for group in groups:
        name = group["experiment_name"]
        for i, seed in enumerate(matrix["seeds"]):
            path = index[(name, seed)]["directory"]/"history.csv"
            if path.exists():
                history = pd.read_csv(path)
                axes[2].plot(history.epoch+1, history.val_outcome_bce, color=colors[name],
                             linestyle=styles[i % len(styles)], label=f"{name} s{seed}", alpha=.85)
    axes[2].set(title="Dev BCE during training", xlabel="Epoch", ylabel="BCE")
    if axes[2].lines:
        axes[2].legend(fontsize=6)
    axes[2].grid(alpha=.2)
    figure.suptitle("Compact NBA MLP: 4D global versus 4D season-specific team vectors")
    figure.text(.5, .025, "Markers: mean across fitted seeds; bars: ±1 seed standard deviation, not confidence intervals.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .065, 1, .93))
    figure.savefig(root/"overview.png", dpi=160)
    plt.close(figure)


def _markdown(root, matrix, groups, winner, comparison):
    config = matrix["config"]
    model = config["model_config"]
    lines = ["# Season-specific team embeddings for whole-game outcomes", "",
        f"Compare **one {model['team_embedding_dim']}D vector per NBA franchise** with **one {model['team_embedding_dim']}D vector per franchise-season**. A franchise's 2020–21 and 2021–22 vectors can change independently. Each team-season uses the same vector at home and away and in regular-season/playoff games. Player vectors remain global {model['player_embedding_dim']}D identities.", "",
        "The compact architecture, all 507 statistics, observed player minute shares, exact minute-weighted pooling, BCE target, dropout and regularization stay fixed. Team vectors are appended after player pooling; no residual identity branch or additional outcome target is introduced.", "",
        "## Protocol", "",
        f"Six-season fixed shuffled whole-game split seed {matrix['split_seed']}: **{matrix['split_counts']['train']:,} train / {matrix['split_counts']['dev']:,} dev / {matrix['split_counts']['test']:,} test**. Fresh training seeds {matrix['seeds']} give {matrix['expected_runs']} fits. Player, encoder, comparison-head and home-bias initializations match within each seed. Team-table shapes intentionally differ. Vocabularies are derived from training games only; unseen identities use a zero vector. Seasons use the saved NBA season string, rather than calendar year.", "",
        f"Kernel L2 is fixed at **{model['kernel_l2']:g}**, embedding L2 at {model['embedding_l2']:g}, dropout at {model['dropout']:g}. Adam learning rate {config['learning_rate']:g}, batch {config['batch_size']}, at most {config['epochs']} epochs with patience {config['patience']}/min_delta {config['min_delta']:g}. Checkpoints and recipe ranking use dev BCE excluding regularization. New checkpoints/vocabularies are frozen before this study's final test evaluation. Test outcomes do not train or select the models.", "",
        "## Results", "",
        "Means ± sample standard deviations across fitted seeds; BCE excludes regularization. These are per-fit results, not an ensemble or confidence intervals.", "",
        "| Team identity | Learned team vectors | Parameters | Train BCE | Dev BCE | Dev−train gap | Test BCE | Test accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        accuracy = _fmt(group["test_non_tie_accuracy_mean"], True)
        if group["test_non_tie_accuracy_std"] is not None:
            accuracy += f" ± {100*group['test_non_tie_accuracy_std']:.2f} pp"
        test_bce = _fmt(group["test_outcome_bce_mean"])
        if group["test_outcome_bce_std"] is not None:
            test_bce += f" ± {_fmt(group['test_outcome_bce_std'])}"
        lines.append(f"| {LABELS[group['experiment_name']]} | {group['known_team_vectors']} | {group['parameters']:,} | {_fmt(group['train_outcome_bce_mean'])} | {_fmt(group['dev_outcome_bce_mean'])} | {_fmt(group['train_dev_bce_gap'])} | {test_bce} | {accuracy} |")
    lines += ["", f"Mean dev BCE selects **{winner['experiment_name']}**. The requested seasonal recipe changes dev BCE by **{comparison['dev_bce_delta']:+.6f}** against the fresh global-team control. Test performance does not determine this choice.", "",
        "## Paired effect of seasonal team identity", "",
        "Candidate minus baseline means season-specific minus global team vectors. Bootstrap intervals resample whole games after averaging each game's loss/correctness across fitted seeds. They condition on the fitted models and exclude training/model-selection uncertainty; they are not multiplicity-adjusted.", ""]
    effect = comparison.get("paired_test")
    if effect:
        bce, accuracy = effect["outcome_bce"], effect["non_tie_accuracy"]
        lines += [f"- Test BCE change: **{bce['delta']:+.6f}**, 95% interval [{bce['ci95'][0]:+.6f}, {bce['ci95'][1]:+.6f}].",
            f"- Test accuracy change: **{100*accuracy['delta']:+.3f} pp**, interval [{100*accuracy['ci95'][0]:+.3f}, {100*accuracy['ci95'][1]:+.3f}] pp."]
        if bce["ci95"][0] <= 0 <= bce["ci95"][1]:
            lines += ["", "The paired BCE interval includes zero, so this comparison does not establish a clear test BCE improvement."]
        elif bce["ci95"][0] > 0:
            lines += ["", "Season-specific vectors have worse test BCE in this comparison, with the conditional paired interval entirely above zero. A higher accuracy at the 0.5 threshold can coexist with worse BCE because BCE also scores prediction confidence on every game."]
        else:
            lines += ["", "Season-specific vectors have lower test BCE in this comparison, with the conditional paired interval entirely below zero. This interval does not include training/model-selection uncertainty."]
    else:
        lines.append("Test evaluation is deferred; only train/dev comparisons are available.")
    lines += ["", "## Team identity reliance on dev", "",
        "Positive perturbation ΔBCE means the fitted model is harmed by removing or mismatching team identities. Seasonal-table permutations can mismatch both franchise and season; they are not restricted to a season. This measures reliance, not causal franchise strength.", "",
        "| Team identity | Median norm | Median update | Masked ΔBCE | Shuffled ΔBCE | Masked probability change |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        diagnostic = group["team_diagnostics"]
        if diagnostic:
            change = diagnostic["masked_dev_mean_absolute_score_change_mean"]
            probability = "—" if change is None else f"{100*change:.4f} pp"
            lines.append(f"| {LABELS[group['experiment_name']]} | {_fmt(diagnostic['median_norm_mean'])} | {_fmt(diagnostic['median_displacement_mean'])} | {_fmt(diagnostic['masked_dev_bce_delta_mean'])} | {_fmt(diagnostic['shuffled_dev_bce_delta_mean'])} | {probability} |")
    by_name = {group["experiment_name"]: group for group in groups}
    global_group, season_group = by_name["global_team"], by_name["team_season"]
    seasonal_diagnostic = season_group["team_diagnostics"]
    if seasonal_diagnostic and seasonal_diagnostic["masked_dev_bce_delta_mean"] < 0:
        lines += ["", "Masking the seasonal identities improves mean dev BCE. Their movement and influence therefore do not, by themselves, establish useful added signal."]
    if (season_group["train_outcome_bce_mean"] < global_group["train_outcome_bce_mean"]
            and season_group["dev_outcome_bce_mean"] > global_group["dev_outcome_bce_mean"]):
        lines += ["", "The seasonal recipe fits train better but has worse dev BCE and a larger train/dev gap. That pattern is consistent with increased overfitting under the fixed training recipe."]
    lines += ["", "## Scope", "",
        "Results are retrospective: inputs include season-final player statistics and actual full-game minutes. They do not establish pregame forecasting performance. The shuffled test cohort was already used in earlier exploratory studies. Seasonal team vectors can represent between-season changes but still pool changes within a season, and a new season absent from training has no learned team-season vector.", "",
        "[Overview](overview.png) · [Grouped metrics](comparison.csv) · [Paired intervals](CI.json)", ""]
    (root/"RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({key: result[key] for key in ("run_count", "test_evaluated_runs", "results")})


if __name__ == "__main__":
    main()
