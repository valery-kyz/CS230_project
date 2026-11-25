"""Inspect regularization/identity reliance and scalar additive player effects.

All performance summaries use DEV metrics already produced by the frozen runs.
This module never reads test predictions or chooses a model on test performance.
Additive coefficients are conditional model associations, not causal ratings.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_improvements_vectors_mpl"))

import numpy as np
import pandas as pd

from experiments.stints_outcome_labels.analyze_embeddings import player_metadata, training_exposure


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = REPO / "project/data/raw_6seasons/profiles/profiles.parquet"


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mean(values):
    values = [float(value) for value in values if value is not None]
    _require(all(math.isfinite(value) for value in values), "Summary values must be finite")
    return float(np.mean(values)) if values else None


def _std(values):
    values = [float(value) for value in values if value is not None]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0. if values else None


def _metrics(record):
    return record.get("metrics", record)


def identity_summary(rows):
    """Summarize matched seed diagnostics without conflating norms with utility."""
    _require(bool(rows), "Require at least one completed run")
    records = [row["diagnostics"] for row in rows]
    configs = [row["config"] for row in rows]
    disabled = {config.get("identity_disabled", False) for config in configs}
    strengths = {config["model_config"]["embedding_l2"] for config in configs}
    _require(len(disabled) == len(strengths) == 1, "Identity controls and penalties must match within a group")
    changes, shuffles, flips, absolute = [], [], [], []
    for diagnostic in records:
        original = _metrics(diagnostic.get("original_dev", {}))
        masked = diagnostic.get("masked_dev")
        if original.get("outcome_bce") is not None and masked is not None:
            changes.append(_metrics(masked)["outcome_bce"] - original["outcome_bce"])
            flips.append(masked.get("decision_flip_fraction"))
            absolute.append(masked.get("mean_absolute_score_change"))
        for shuffled in diagnostic.get("shuffled_dev", []):
            if original.get("outcome_bce") is not None:
                shuffles.append(_metrics(shuffled)["outcome_bce"] - original["outcome_bce"])
    norms = [record["median_norm"] for record in records]
    initial = [record["initial_median_norm"] for record in records]
    shrinkage = [1. - norm / start for norm, start in zip(norms, initial) if start > 0]
    bces = [row["metrics"]["dev"]["metrics"]["outcome_bce"] for row in rows]
    accuracies = [row["metrics"]["dev"]["metrics"].get("non_tie_accuracy") for row in rows]
    return dict(
        split_policy=configs[0]["split_policy"], experiment_name=configs[0]["experiment_name"],
        stage=configs[0]["stage"], variant=configs[0]["variant"],
        parent_experiment=configs[0].get("parent_experiment"),
        seeds=sorted(config["seed"] for config in configs), seed_count=len(rows),
        embedding_l2=float(next(iter(strengths))), identity_disabled=bool(next(iter(disabled))),
        median_norm_mean=_mean(norms), median_norm_std=_std(norms),
        initial_median_norm_mean=_mean(initial), median_norm_shrinkage_mean=_mean(shrinkage),
        median_displacement_mean=_mean([record["median_displacement"] for record in records]),
        masked_dev_bce_delta_mean=_mean(changes), masked_dev_bce_delta_std=_std(changes),
        shuffled_dev_bce_delta_mean=_mean(shuffles),
        masked_dev_mean_absolute_score_change=_mean(absolute), masked_dev_decision_flips_mean=_mean(flips),
        dev_outcome_bce_mean=_mean(bces), dev_outcome_bce_std=_std(bces),
        dev_non_tie_accuracy_mean=_mean(accuracies),
    )


def additive_player_summary(coefficient_rows, exposure, metadata=None):
    """Align scalar effects by NBA identity, not by model-specific row number.

    coefficient_rows contains (seed, {player_id: scalar}) for one experiment
    and split policy. All runs must use exactly the retained-training vocabulary.
    """
    metadata = metadata or {}
    _require(bool(coefficient_rows), "Require additive coefficients")
    seeds = [seed for seed, _ in coefficient_rows]
    _require(len(seeds) == len(set(seeds)), "Duplicate coefficient seeds")
    players = set(coefficient_rows[0][1])
    _require(players == set(exposure) and all(set(values) == players for _, values in coefficient_rows),
             "Additive identities and training exposure must match across seeds")
    ordered = sorted(players, key=int)
    values = np.asarray([[mapping[player] for player in ordered] for _, mapping in coefficient_rows], np.float64)
    _require(np.isfinite(values).all(), "Additive effects must be finite")
    table = pd.DataFrame(dict(
        player_id=ordered, player_name=[metadata.get(player, {}).get("name", player) for player in ordered],
        train_appearances=[exposure[player]["appearances"] for player in ordered],
        train_minutes=[exposure[player]["minutes"] for player in ordered],
        coefficient_mean=values.mean(axis=0),
        coefficient_std=values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(ordered)),
        coefficient_min=values.min(axis=0), coefficient_max=values.max(axis=0), seed_count=len(values)))
    spread = float(np.max(values.max(axis=0) - values.min(axis=0)))
    return table, dict(seeds=sorted(seeds), seed_count=len(seeds), players=len(ordered),
                       maximum_across_seed_coefficient_range=spread,
                       identical_across_seeds=bool(np.array_equal(values, np.repeat(values[:1], len(values), axis=0))))


def _discover(root):
    rows, keys, directories = [], set(), {}
    for path in sorted(root.glob("*/*/seed_*/metrics.json")):
        directory = path.parent
        config = _read(directory / "config.json")
        metrics = _read(path)
        _require("dev" in metrics, f"Incomplete dev fit: {directory}")
        _require(config.get("checkpoint_metric") == "val_outcome_bce", "Require common DEV BCE selection")
        key = config.get("split_policy"), config.get("experiment_name"), config.get("seed")
        _require(key not in keys, f"Duplicate completed run: {key}")
        keys.add(key)
        source = str(Path(config["data_dir"]).resolve())
        reference = directories.setdefault(key[0], source)
        _require(reference == source, "A split policy cannot mix input datasets")
        diagnostic_path = directory / "embedding_diagnostics.json"
        diagnostics = _read(diagnostic_path) if diagnostic_path.is_file() else None
        rows.append(dict(directory=directory, config=config, metrics=metrics, diagnostics=diagnostics))
    _require(bool(rows), "No completed model-improvement runs found")
    manifest = _read(root / "matrix.json") if (root / "matrix.json").is_file() else {}
    if "expected_runs" in manifest:
        _require(len(rows) == manifest["expected_runs"], "Wait for every declared fit before vector analysis")
    return rows, manifest


def _scalar_effects(directory):
    # Importing the module registers the custom layers before safe model loading.
    from . import model as registered_model
    import keras
    vocabulary = _read(directory / "vocabulary.json")
    _require(set(vocabulary.values()) == set(range(1, len(vocabulary) + 1)), "Invalid saved vocabulary")
    network = keras.models.load_model(directory / "best.keras")
    table = np.asarray(network.get_layer("player_effects").get_weights()[0], np.float64)
    _require(table.shape == (len(vocabulary) + 1, 1), "Additive coefficient table and vocabulary disagree")
    result = {player: float(table[index, 0]) for player, index in vocabulary.items()}
    del network
    keras.backend.clear_session()
    return result, vocabulary


def _plot(root, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    policies = sorted({row["split_policy"] for row in groups}, key=lambda value: value != "chronological")
    if not policies:
        return None
    figure, axes = plt.subplots(len(policies), 2, figsize=(14, 4 * len(policies)), squeeze=False)
    priority = {name: index for index, name in enumerate(("baseline", "low_l2", "no_l2", "no_identity",
                                                        "context_embeddings", "context_no_identity"))}
    for index, policy in enumerate(policies):
        rows = sorted([row for row in groups if row["split_policy"] == policy],
                      key=lambda row: (priority.get(row["experiment_name"], 100), row["experiment_name"]))
        labels = [row["experiment_name"].replace("_", " ") for row in rows]
        colors = ["#9ca3af" if row["identity_disabled"] else "#2563eb" for row in rows]
        x = np.arange(len(rows))
        axes[index, 0].bar(x, [row["median_norm_mean"] for row in rows], color=colors,
            yerr=[row["median_norm_std"] or 0 for row in rows], capsize=3)
        axes[index, 0].set_ylabel("Mean seed-median vector norm")
        axes[index, 0].set_title(f"{policy}: identity magnitude (gray = disabled)")
        usable = [row for row in rows if row["masked_dev_bce_delta_mean"] is not None]
        axes[index, 1].bar(np.arange(len(usable)), [row["masked_dev_bce_delta_mean"] for row in usable],
            yerr=[row["masked_dev_bce_delta_std"] or 0 for row in usable], capsize=3, color="#7c3aed")
        axes[index, 1].set_xticks(np.arange(len(usable)),
                                [row["experiment_name"].replace("_", " ") for row in usable],
                                rotation=25, ha="right", fontsize=8)
        axes[index, 1].axhline(0, color="#737373", linewidth=.8)
        axes[index, 1].set_ylabel("DEV BCE(masked IDs) − BCE(original)")
        axes[index, 1].set_title("Positive = masking worsens the frozen model's DEV loss")
        axes[index, 0].set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        for axis in axes[index]:
            axis.grid(axis="y", alpha=.2)
    figure.suptitle("Regularization changes identity magnitude; predictive value requires matched DEV comparisons")
    figure.tight_layout(rect=(0, 0, 1, .95))
    path = root / "identity_regularization.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path)


def _fmt(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def _markdown(summary, players):
    groups = summary["embedding_groups"]
    lines = ["# Player identity and additive-effect analysis", "",
        "This analysis uses completed DEV metrics, frozen checkpoint weights, and training-only exposure counts. It does not read test predictions or select models on test performance.", "",
        "## Embedding regularization and identity reliance", "",
        "Means below are across fitted seeds. A larger norm establishes that a penalty permits larger vectors; it does not establish improved prediction. The no-identity control retains the same MLP width but IDs were zero throughout training and evaluation. Its unused raw embedding table can retain its random initialization, so its norm is not evidence of a functioning identity path.", "",
        "| Policy | Experiment | Seeds | L2 | IDs disabled | Mean median norm | DEV BCE | Masked DEV ΔBCE | Shuffled DEV ΔBCE |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in groups:
        lines.append(f"| {row['split_policy']} | {row['experiment_name']} | {row['seed_count']} | {row['embedding_l2']:g} | {row['identity_disabled']} | {row['median_norm_mean']:.6f} | {row['dev_outcome_bce_mean']:.6f} | {_fmt(row['masked_dev_bce_delta_mean'], 8)} | {_fmt(row['shuffled_dev_bce_delta_mean'], 8)} |")
    lines += ["", "Mask/shuffle deltas hold statistics and duration fixed. Positive ΔBCE means removing/mismatching identity worsens that frozen model's DEV loss. Compare full retrained variants against no_identity to assess incremental value; inference perturbations alone are not a retrained ablation.", "",
        "## Scalar additive player effects", "",
        "The baseline logit is sqrt(stint minutes) × (sum of home player effects − sum of away player effects) + a learned home bias. additive_context also adds a linear pre-stint-context term. Coefficients are on this logit scale, not points or win percentages. OOV row zero is masked and excluded. Adding the same constant to all player effects leaves the home-minus-away contrast unchanged because both lineups have five players; L2 and initialization choose a representation within that non-identifiability.", "",
        "Top/bottom lists are descriptive among players with at least the declared number of training stint appearances. A coefficient can absorb team, teammate, opposition, role and season effects. It is not a causal player rating.", ""]
    for group in summary["additive_groups"]:
        eligible = players.loc[(players.split_policy == group["split_policy"])
            & (players.experiment_name == group["experiment_name"])
            & (players.train_appearances >= summary["min_appearances"])]
        top = eligible.nlargest(5, "coefficient_mean")
        bottom = eligible.nsmallest(5, "coefficient_mean")
        lines += [f"### {group['split_policy']} / {group['experiment_name']}", "",
            f"Seeds: {', '.join(map(str, group['seeds']))}; {group['players']} training identities. Maximum coefficient range across seeds: {group['maximum_across_seed_coefficient_range']:.8g}. Identical across seeds: **{group['identical_across_seeds']}**.", "",
            f"Mean DEV BCE: {_fmt(group['dev_outcome_bce_mean'])}; masking IDs changes DEV BCE by {_fmt(group.get('masked_dev_bce_delta_mean'), 8)} and shuffled IDs by {_fmt(group.get('shuffled_dev_bce_delta_mean'), 8)}. These perturbations describe this identity-only model's reliance; they do not establish added value beyond the fixed player statistics.", "",
            "| End | Player | NBA ID | Training appearances | Mean coefficient | Across-seed SD |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
        for label, frame in (("Top", top), ("Bottom", bottom)):
            for row in frame.itertuples():
                lines.append(f"| {label} | {row.player_name} | {row.player_id} | {row.train_appearances:,} | {row.coefficient_mean:+.6f} | {row.coefficient_std:.7f} |")
    lines += ["", "## Interpretation limits", "",
        "- All additive player effects and linear context effects start at zero. With fixed-order batches and deterministic optimization, repeated seeds have no random starting weights; zero across-seed dispersion is a deterministic control, not three independent estimates of player ability.",
        "- Exposure counts/minutes use retained training rows only. Latest available names are descriptive annotations only. One player effect is shared across all six seasons, and cannot isolate time-varying ability.",
        "- Weak-penalty models can learn larger IDs and still generalize no better. Use mean DEV loss and paired, same-cohort comparisons rather than embedding magnitude to judge utility.",
        "- These outcomes remain half-credit scores (win=1, tie=0.5, loss=0) conditional on known stint duration. Coefficients are not outright win probabilities.",
        "- The source uses same-season-final features. These are retrospective results. Additive identity models also inherit lineup collinearity and limited exposure for rare players.",
        "", "[Complete numerical analysis](SUMMARYVECTORS.json) · [All scalar effects](player_effects.csv)"]
    if summary.get("identity_plot"):
        lines += ["", "[Identity norm/reliance plot](identity_regularization.png)"]
    return "\n".join(lines) + "\n"


def run(run_root, *, raw_profiles=DEFAULT_PROFILES, min_appearances=100):
    root = Path(run_root).resolve()
    _require(isinstance(min_appearances, int) and not isinstance(min_appearances, bool)
             and min_appearances >= 1, "min_appearances must be a positive integer")
    rows, manifest = _discover(root)
    expected_seeds = sorted(manifest.get("seeds", sorted({row["config"]["seed"] for row in rows})))
    groups = {}
    for row in rows:
        config = row["config"]
        groups.setdefault((config["split_policy"], config["experiment_name"]), []).append(row)
    for key, selected in groups.items():
        _require(sorted(row["config"]["seed"] for row in selected) == expected_seeds,
                 f"Incomplete declared seed group: {key}")
    embeddings = [identity_summary(selected) for selected in groups.values()
                  if selected[0]["diagnostics"] is not None
                  and selected[0]["diagnostics"].get("layer") == "player_embeddings"]
    metadata = player_metadata(raw_profiles)
    tables, additive, exposures = [], [], {}
    for (policy, experiment), selected in groups.items():
        if selected[0]["config"]["variant"] not in {"additive", "additive_context"}:
            continue
        coefficient_rows = []
        for row in selected:
            values, vocabulary = _scalar_effects(row["directory"])
            source = str(Path(row["config"]["data_dir"]).resolve())
            if source not in exposures:
                exposures[source] = (training_exposure(source, vocabulary), vocabulary)
            else:
                _require(exposures[source][1] == vocabulary, "Additive seed vocabularies differ")
            coefficient_rows.append((row["config"]["seed"], values))
        frame, stability = additive_player_summary(coefficient_rows, exposures[source][0], metadata)
        frame.insert(0, "experiment_name", experiment)
        frame.insert(0, "split_policy", policy)
        tables.append(frame)
        mask_deltas, shuffle_deltas = [], []
        for row in selected:
            diagnostic = row.get("diagnostics") or {}
            original = _metrics(diagnostic.get("original_dev", {}))
            if "outcome_bce" not in original:
                continue
            if diagnostic.get("masked_dev"):
                mask_deltas.append(_metrics(diagnostic["masked_dev"])["outcome_bce"] - original["outcome_bce"])
            shuffle_deltas.extend(_metrics(record)["outcome_bce"] - original["outcome_bce"]
                                  for record in diagnostic.get("shuffled_dev", []))
        additive.append(dict(split_policy=policy, experiment_name=experiment,
            dev_outcome_bce_mean=_mean([row["metrics"]["dev"]["metrics"]["outcome_bce"] for row in selected]),
            masked_dev_bce_delta_mean=_mean(mask_deltas), shuffled_dev_bce_delta_mean=_mean(shuffle_deltas),
            additive_l2=float(selected[0]["config"]["model_config"]["additive_l2"]), **stability))
    players = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=[
        "split_policy", "experiment_name", "player_id", "player_name", "train_appearances", "train_minutes",
        "coefficient_mean", "coefficient_std", "coefficient_min", "coefficient_max", "seed_count"])
    players.to_csv(root / "player_effects.csv", index=False)
    plot = _plot(root, embeddings)
    summary = dict(run_count=len(rows), analysis_partition="dev", min_appearances=min_appearances,
        expected_seeds=expected_seeds, embedding_groups=embeddings, additive_groups=additive,
        test_predictions_read=False, additive_zero_initialized=True,
        raw_profiles=str(Path(raw_profiles).resolve()), player_rows=len(players), identity_plot=plot)
    _write(root / "SUMMARYVECTORS.json", summary)
    (root / "SUMMARYVECTORS.md").write_text(_markdown(summary, players))
    return dict(run_count=len(rows), results=str(root / "SUMMARYVECTORS.md"),
                json=str(root / "SUMMARYVECTORS.json"), player_effects=str(root / "player_effects.csv"),
                identity_plot=plot, embedding_groups=embeddings, additive_groups=additive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--raw-profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--min-appearances", type=int, default=100)
    args = parser.parse_args()
    result = run(args.run_root, raw_profiles=args.raw_profiles, min_appearances=args.min_appearances)
    print(json.dumps({key: value for key, value in result.items() if key not in {"embedding_groups", "additive_groups"}}, indent=2))


if __name__ == "__main__":
    main()
