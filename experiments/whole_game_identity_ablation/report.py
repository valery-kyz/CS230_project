"""Compare matched co-play attention experiments from saved predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.whole_game_training_seasons.pooling_report import check_alignment, load_predictions
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals, read_json


LABELS = {
    "ridge": "Linear ridge",
    "baseline": "Ridge + co-play attention",
    "player_8d": "8D player vectors",
    "franchise": "Franchise strength",
    "franchise_season": "Franchise + season strength",
    "player_scalar": "Minute-weighted player strength",
    "team_4d_pool": "4D team-season vectors after pooling",
    "team_4d_query": "4D team-season vectors in attention queries",
    "team_gate_4d": "4D team-season gate on player features",
    "team_gate_32d": "32D team-season gate on player features",
    "team_append_32d": "32D team-season vector appended to player stats",
    "joint_ridge": "Jointly trained ridge + co-play attention",
    "joint_ridge_anchored": "Jointly trained ridge + co-play attention with anchoring",
}
JOINT_RIDGE_VARIANTS = ("joint_ridge", "joint_ridge_anchored")
PROTOCOL_LABELS = {"chronological": "Chronological", "shuffled": "Shuffled whole games"}
SPLITS = ("dev", "test")
ADDITIONAL_PAIRS = (
    ("franchise_season", "franchise"),
    ("player_8d", "player_scalar"),
    ("team_4d_query", "team_4d_pool"),
    ("team_gate_32d", "team_gate_4d"),
    ("team_append_32d", "team_gate_32d"),
    ("joint_ridge_anchored", "joint_ridge"),
)


def _load_run(output, seed, variants, arms):
    folder = output / f"seed_{seed}"
    fit = read_json(folder / "fit.json")
    if fit.get("seed", seed) != seed or fit.get("test_used_during_training"):
        raise ValueError(f"Unexpected training configuration in {folder}")
    context, rows, metrics = {}, {}, {}
    for split in SPLITS:
        context[split], _ = load_predictions(folder, split, "baseline")
        winners = context[split][2] > 0
        rows[split], metrics[split] = {}, {}
        for arm in arms:
            actual, scores = load_predictions(folder, split, arm)
            check_alignment(context[split], actual, f"{folder}/{split}/{arm}")
            per_game = np.column_stack(((scores > 0) == winners, np.logaddexp(0, scores) - winners * scores))
            rows[split][arm] = per_game
            metrics[split][arm] = dict(zip(METRICS, per_game.mean(axis=0).tolist()))
    if any(np.intersect1d(a, b).size for a, b in zip(context["dev"][:2], context["test"][:2])):
        raise ValueError(f"Development and test games overlap in {folder}")

    fits = {arm: fit["variants"][arm] for arm in variants}
    for arm, measured in fits.items():
        history = measured["history"]
        epochs = [row["epoch"] for row in history]
        if not epochs or epochs != sorted(set(epochs)) or any(
            not np.isfinite(row[key]) for row in history for key in ("train_log_loss", "dev_log_loss")
        ):
            raise ValueError(f"Invalid training history for {arm} in {folder}")
        best = min(history, key=lambda row: row["dev_log_loss"])
        if best["epoch"] != measured["best_epoch"] or not np.isclose(
            best["dev_log_loss"], metrics["dev"][arm]["log_loss"], atol=1e-7, rtol=1e-7
        ):
            raise ValueError(f"Selected development epoch disagrees with saved predictions for {arm} in {folder}")
    coverage = fit.get("coverage", {})
    if (test_coverage := folder / "test_coverage.json").is_file():
        coverage["test"] = read_json(test_coverage)
    result = dict(seed=seed, protocol=fit["protocol"], coverage=coverage,
                  split_games={**fit.get("counts", {}), **{split: len(context[split][0]) for split in SPLITS}},
                  variants=fits, **metrics)
    return result, context, rows


def _repeated_game_check(contexts):
    ids = np.concatenate([context[0] for context in contexts])
    order = np.argsort(ids)
    repeated = ids[order][1:] == ids[order][:-1]
    for index in (1, 2):
        ordered = np.concatenate([context[index] for context in contexts])[order]
        if np.any(ordered[1:][repeated] != ordered[:-1][repeated]):
            raise ValueError("Repeated games disagree on source index or target margin")
    return ids


def _summaries(runs, arms):
    result = {}
    for split in SPLITS:
        result[split] = {}
        for arm in arms:
            result[split][arm] = {}
            for metric in METRICS:
                values = np.array([run[split][arm][metric] for run in runs])
                result[split][arm][metric] = dict(mean=float(values.mean()),
                                                  sd=float(values.std(ddof=1)) if len(values) > 1 else None)
    return result


def _mean_sd(entry, percent=False):
    scale, suffix, precision = (100, "%", 2) if percent else (1, "", 4)
    mean = f"{scale * entry['mean']:.{precision}f}{suffix}"
    if entry["sd"] is None:
        return mean
    sd = f"{scale * entry['sd']:.{precision}f}"
    return f"{mean} ± {sd}{' pp' if percent else ''}"


def _difference(entry, key, factor, digits):
    delta = factor * entry["difference"][key]
    lower, upper = [factor * value for value in entry["bootstrap"]["intervals"][key]]
    return f"{delta:+.{digits}f} [{lower:+.{digits}f}, {upper:+.{digits}f}]"


def _plot_loss(output, runs, variants, labels):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.6 * len(runs)), squeeze=False,
                             sharex="row", layout="constrained")
    for run, panels in zip(runs, axes):
        for partition, ax in zip(("train", "dev"), panels):
            name = "Training" if partition == "train" else "Validation"
            ax.set_title(f"Seed {run['seed']} · {name}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Winner log loss")
            metric = f"{partition}_log_loss"
            for arm in variants:
                fit = run["variants"][arm]
                history = fit["history"]
                line, = ax.plot([row["epoch"] for row in history], [row[metric] for row in history],
                                label=labels.get(arm, arm))
                selected = next(row for row in history if row["epoch"] == fit["best_epoch"])
                ax.scatter(selected["epoch"], selected[metric], color=line.get_color(), s=18, zorder=3)
    axes[0, 1].legend(fontsize=7)
    filename = "loss.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    return filename


def _markdown(result, variants, labels):
    summary = result["summary"]
    section = PROTOCOL_LABELS.get(result["protocol"], result["protocol"])
    seeds = ", ".join(str(run["seed"]) for run in result["runs"])
    selected = labels.get(result["selected_by_dev"], result["selected_by_dev"])
    joint_ridge = any(arm in variants for arm in JOINT_RIDGE_VARIANTS)
    if joint_ridge:
        title = "Joint training of ridge and co-play attention"
    elif "ridge" in summary["dev"]:
        title = "Player and team identities in whole-game co-play attention"
    else:
        title = "Player and team identities in standalone co-play attention"
    lines = [
        f"# {title}", "",
        f"{section} split with seeds {seeds} and {result['unique_test_games']:,} distinct test games. "
        "The models use actual co-play minutes and season-end player profiles, so the comparison "
        "describes completed games. Validation log loss chooses the checkpoint for every run.", "",
        "| Model | Validation log loss | Test log loss | Test winner accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for arm in summary["dev"]:
        dev, test = (summary[split][arm] for split in SPLITS)
        lines.append(f"| {labels.get(arm, arm)} | {_mean_sd(dev['log_loss'])} | "
                     f"{_mean_sd(test['log_loss'])} | {_mean_sd(test['accuracy'], percent=True)} |")
    lines.extend([
        "", f"Validation log loss selects **{selected}** among the attention models. "
        "Values are means across seeds with sample standard deviations where available.", "",
        "## Paired changes on the test games", "",
        "Differences subtract the second model from the first. Lower log loss and higher accuracy are better. "
        "The 95% intervals resample whole games while holding the fitted models fixed. "
        "Repeated appearances across seeds are resampled together.", "",
        "| Comparison | Change in log loss | Change in accuracy (pp) |",
        "| --- | ---: | ---: |",
    ])
    for entry in result["paired_test"].values():
        arm, base = entry["candidate"], entry["reference"]
        lines.append(f"| {labels.get(arm, arm)} vs {labels.get(base, base)} | "
                     f"{_difference(entry, 'log_loss', 1, 4)} | {_difference(entry, 'accuracy', 100, 2)} |")
    masked_rows, ridge_updates = [], []
    for arm in variants:
        diagnostics = [run["variants"][arm].get("diagnostics", {}) for run in result["runs"]]
        drops = [row["dev_masked_delta_log_loss"] for row in diagnostics if "dev_masked_delta_log_loss" in row]
        ratios = [row["id_scale_ratio"] for row in diagnostics if "id_scale_ratio" in row]
        if drops or ratios:
            drop = f"{np.mean(drops):+.4f}" if drops else "—"
            ratio = f"{np.mean(ratios):.2%}" if ratios else "—"
            masked_rows.append(f"| {labels.get(arm, arm)} | {drop} | {ratio} |")
        updates = [row["dev_mean_abs_linear_logit_update"] for row in diagnostics
                   if "dev_mean_abs_linear_logit_update" in row]
        update_losses = [row["dev_log_loss_change_without_linear_update"] for row in diagnostics
                         if "dev_log_loss_change_without_linear_update" in row]
        if updates or update_losses:
            update = f"{np.mean(updates):.4f}" if updates else "—"
            update_loss = f"{np.mean(update_losses):+.4f}" if update_losses else "—"
            ridge_updates.append(f"| {labels.get(arm, arm)} | {update} | {update_loss} |")
    if masked_rows and not joint_ridge:
        lines.extend([
            "", "## Validation identity diagnostics", "",
            "A positive change means masking the identity worsens log loss. "
            "The scale compares the projected identity contribution with the projected player stats.", "",
            "| Model | Change in log loss after masking | Relative identity scale |",
            "| --- | ---: | ---: |", *masked_rows,
        ])
    if ridge_updates:
        lines.extend([
            "", "## Changes to the ridge score on validation", "",
            "The values measure the average absolute change in the ridge branch’s win logit "
            "after joint training. A positive change in log loss means removing the ridge update "
            "from the fitted model worsens predictions.", "",
            "| Model | Mean absolute ridge logit change | Change in log loss with ridge update removed |",
            "| --- | ---: | ---: |", *ridge_updates,
        ])
    if all("test" in run["coverage"] for run in result["runs"]):
        test_coverage = [run["coverage"]["test"] for run in result["runs"]]
        player = np.mean([row["known_player_slots"] for row in test_coverage])
        team_season = np.mean([row["known_team_season_slots"] for row in test_coverage])
        lines.extend(["", f"On test, {player:.2%} of active player slots and {team_season:.2%} of team-season "
                      "slots had identities seen in training. Coverage is averaged across seeds."])
    lines.extend(["", f"[Training and validation loss by seed]({result['loss_plot']})"])
    return "\n".join(lines) + "\n"


def write_report(output: Path, seeds: tuple[int, ...], variants: tuple[str, ...], *, include_ridge: bool = True):
    output = Path(output)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require unique training seeds")
    if "baseline" not in variants or len(set(variants)) != len(variants) or "ridge" in variants:
        raise ValueError("Require unique fitted variants including baseline, with ridge loaded separately")
    arms = ("ridge", *variants) if include_ridge else variants
    if any(arm in variants for arm in JOINT_RIDGE_VARIANTS):
        labels = {**LABELS, "baseline": "Frozen ridge + co-play attention"}
    else:
        labels = LABELS if include_ridge else {**LABELS, "baseline": "Standalone co-play attention"}
    runs, contexts, rows = zip(*(_load_run(output, seed, variants, arms) for seed in seeds))
    protocol = runs[0]["protocol"]
    if any(run["protocol"] != protocol for run in runs):
        raise ValueError("The report requires a single split protocol")
    if protocol == "chronological":
        for context in contexts[1:]:
            for split in SPLITS:
                check_alignment(contexts[0][split], context[split], f"fixed chronological {split} split")
    _repeated_game_check([context[split] for context in contexts for split in SPLITS])
    game_ids = np.concatenate([context["test"][0] for context in contexts])

    comparisons = [(arm, "baseline") for arm in variants if arm != "baseline"]
    comparisons.extend((arm, base) for arm, base in ADDITIONAL_PAIRS if arm in variants and base in variants)
    paired = {}
    for arm, base in comparisons:
        delta = np.concatenate([value["test"][arm] - value["test"][base] for value in rows])
        paired[f"{arm}_vs_{base}"] = dict(candidate=arm, reference=base,
            difference=dict(zip(METRICS, delta.mean(axis=0).tolist())),
            bootstrap=clustered_intervals(game_ids, delta))
    summary = _summaries(runs, arms)
    selected = min(variants, key=lambda arm: summary["dev"][arm]["log_loss"]["mean"])
    result = dict(protocol=protocol, runs=runs, summary=summary, selected_by_dev=selected,
                  unique_test_games=len(np.unique(game_ids)), test_predictions=len(game_ids),
                  paired_test=paired, loss_plot=_plot_loss(output, runs, variants, labels))
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(_markdown(result, variants, labels))
    return result
