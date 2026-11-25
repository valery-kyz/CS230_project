"""DEV-only reliance diagnostics and descriptive geometry of ID-only vectors.

Never reads held-out prediction arrays or selects models using test performance.
Player vectors describe associations in this model, not causal ability ratings.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_embedding_only_mpl"))

import numpy as np
import pandas as pd

from experiments.stints_outcome_labels.analyze_embeddings import (
    ANCHOR_NAMES, cosine_neighbors, pca_geometry, player_metadata,
    position_neighbor_agreement, training_exposure, vector_geometry,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = REPO / "project/data/raw_6seasons/profiles/profiles.parquet"
DEFAULT_REFERENCE = REPO / "experiments/stints_model_improvements/outputs/three_steps_min60"


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _metrics(value):
    return value.get("metrics", value)


def _mean(values):
    clean = [float(value) for value in values if value is not None]
    _require(all(math.isfinite(value) for value in clean), "Summary values must be finite")
    return float(np.mean(clean)) if clean else None


def _std(values):
    clean = [float(value) for value in values if value is not None]
    _require(all(math.isfinite(value) for value in clean), "Summary values must be finite")
    return float(np.std(clean, ddof=1)) if len(clean) > 1 else 0. if clean else None


def identity_summary(rows):
    """Aggregate diagnostics across fits; first average shuffles within each fit."""
    _require(bool(rows), "Require completed ID-only fits")
    configs = [row["config"] for row in rows]
    keys = {(c["split_policy"], c["experiment_name"], c["model_config"]["embedding_l2"]) for c in configs}
    _require(len(keys) == 1, "Split policy, experiment and penalty must match within a group")
    seeds = [c["seed"] for c in configs]
    _require(len(seeds) == len(set(seeds)), "Duplicate seeds in identity summary")
    diagnostics = [row["diagnostics"] for row in rows]
    delta, flips, absolute, shuffle_delta, shuffle_flips = [], [], [], [], []
    for diagnostic in diagnostics:
        original = _metrics(diagnostic["original_dev"])["outcome_bce"]
        masked = diagnostic["masked_dev"]
        delta.append(_metrics(masked)["outcome_bce"] - original)
        flips.append(masked["decision_flip_fraction"])
        absolute.append(masked["mean_absolute_score_change"])
        shuffled = diagnostic.get("shuffled_dev", [])
        shuffle_delta.append(_mean([_metrics(value)["outcome_bce"] - original for value in shuffled]))
        shuffle_flips.append(_mean([value.get("decision_flip_fraction") for value in shuffled]))
    dev = [_metrics(row["dev"]) for row in rows]
    result = dict(split_policy=configs[0]["split_policy"], experiment_name=configs[0]["experiment_name"],
                  embedding_l2=float(configs[0]["model_config"]["embedding_l2"]),
                  seeds=sorted(seeds), seed_count=len(rows))
    fields = dict(median_norm=[d["median_norm"] for d in diagnostics],
        initial_median_norm=[d["initial_median_norm"] for d in diagnostics],
        median_displacement=[d["median_displacement"] for d in diagnostics],
        masked_dev_bce_delta=delta, masked_dev_decision_flips=flips,
        masked_dev_mean_absolute_score_change=absolute,
        shuffled_dev_bce_delta=shuffle_delta, shuffled_dev_decision_flips=shuffle_flips,
        dev_outcome_bce=[d["outcome_bce"] for d in dev],
        dev_non_tie_accuracy=[d.get("non_tie_accuracy") for d in dev])
    for key, values in fields.items():
        result[key + "_mean"], result[key + "_std"] = _mean(values), _std(values)
    return result


def _discover(root):
    rows, keys, sources = [], set(), {}
    for path in sorted(root.glob("*/*/seed_*/metrics.json")):
        directory = path.parent
        config = _read(directory / "config.json")
        _require(config.get("checkpoint_metric") == "val_outcome_bce", "Require common DEV BCE selection")
        _require(config.get("uses_fixed_player_statistics", False) is False,
                 "ID-only analysis cannot include fixed player statistics")
        key = config["split_policy"], config["experiment_name"], config["seed"]
        _require(key not in keys, f"Duplicate completed run: {key}")
        keys.add(key)
        source = str(Path(config["data_dir"]).resolve())
        _require(sources.setdefault(key[0], source) == source, "A split policy cannot mix datasets")
        metrics = _read(path)
        _require("dev" in metrics, f"Missing DEV metrics: {directory}")
        diagnostic = _read(directory / "embedding_diagnostics.json")
        _require(diagnostic.get("identity_path", True) and not diagnostic.get("identity_disabled", False),
                 "Require an active learned identity path")
        rows.append(dict(directory=directory, config=config, dev=metrics["dev"], diagnostics=diagnostic))
    _require(bool(rows), "No completed ID-only fits found")
    manifest = _read(root / "matrix.json") if (root / "matrix.json").is_file() else {}
    expected = manifest.get("expected_runs", manifest.get("expected_fits"))
    if expected is not None:
        _require(len(rows) == expected, "Wait for every declared fit before vector analysis")
    expected_seeds = set(manifest.get("seeds", [42, 43, 44]))
    for policy, experiment in sorted({key[:2] for key in keys}):
        actual = {key[2] for key in keys if key[:2] == (policy, experiment)}
        _require(actual == expected_seeds, "Require every declared seed within each configuration")
    return rows, manifest


def _embedding_table(directory):
    """Read saved row mapping, excluding OOV; reject networks with stat inputs."""
    from . import model as _registered_model  # Register serializable custom layers.
    import keras
    vocabulary = _read(directory / "vocabulary.json")
    _require(vocabulary and all(str(int(key)) == key and int(key) > 0 for key in vocabulary),
             "Vocabulary must contain canonical positive NBA identities")
    _require(all(isinstance(value, int) and not isinstance(value, bool) for value in vocabulary.values())
             and set(vocabulary.values()) == set(range(1, len(vocabulary) + 1)), "Invalid saved vocabulary rows")
    network = keras.models.load_model(directory / "best.keras", compile=False)
    try:
        inputs = {value.name.split(":")[0] for value in network.inputs}
        _require({"home_ids", "away_ids"}.issubset(inputs)
                 and inputs.issubset({"home_ids", "away_ids", "minutes", "duration", "context"}),
                 "ID-only checkpoint has unexpected inputs or fixed player statistics")
        table = np.asarray(network.get_layer("player_embeddings").get_weights()[0], dtype=np.float64)
        initial = np.asarray(np.load(directory / "initial_identity.npy", allow_pickle=False), dtype=np.float64)
        _require(table.ndim == 2 and table.shape[0] == len(vocabulary) + 1 and initial.shape == table.shape,
                 "Checkpoint, initialization and vocabulary disagree")
        _require(np.isfinite(table).all() and np.isfinite(initial).all(), "Nonfinite player vectors")
        ordered = [key for key, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
        return ordered, table[1:].copy(), initial[1:].copy(), vocabulary
    finally:
        del network
        keras.backend.clear_session()


def cross_seed_neighbors(rows, count=5):
    """Compare neighbors by NBA identity in the common reliable cohort.

    Independent orthogonal rotations preserve cosine neighborhoods. More general
    learned basis changes need not do so; low overlap alone cannot refute utility.
    """
    _require(isinstance(count, int) and count > 0, "Neighbor count must be positive")
    _require(len(rows) > 1, "Require at least two seeds")
    seeds = [row["seed"] for row in rows]
    _require(len(set(seeds)) == len(seeds), "Duplicate neighbor-analysis seeds")
    lookups, eligible = [], []
    for row in rows:
        ids = [str(value) for value in row["player_ids"]]
        vectors, reliable = np.asarray(row["vectors"], float), np.asarray(row["reliable"], bool)
        _require(len(set(ids)) == len(ids) and vectors.ndim == 2 and len(vectors) == len(ids)
                 and reliable.shape == (len(ids),), "Vector rows and player identities must align")
        _require(np.isfinite(vectors).all(), "Nonfinite neighbor vectors")
        lookups.append({player: index for index, player in enumerate(ids)})
        eligible.append({player for index, player in enumerate(ids)
                         if reliable[index] and np.linalg.norm(vectors[index]) > 1e-10})
    common = sorted(set.intersection(*eligible), key=int)
    k = min(count, max(0, len(common) - 1))
    if k == 0:
        return dict(common_reliable_players=len(common), neighbors_per_player=k, pairs=[],
                    mean_neighbor_overlap=None, random_expected_overlap=None)
    neighborhoods = []
    for row, lookup in zip(rows, lookups):
        matrix = np.asarray(row["vectors"])[[lookup[player] for player in common]]
        neighborhoods.append(cosine_neighbors(matrix, count=k))
    pairs = []
    for left, right in itertools.combinations(range(len(rows)), 2):
        fractions = []
        for index in range(len(common)):
            a = {common[other] for other, _ in neighborhoods[left][index]}
            b = {common[other] for other, _ in neighborhoods[right][index]}
            fractions.append(len(a & b) / k)
        pairs.append(dict(seeds=[seeds[left], seeds[right]], players=len(common),
                          mean_neighbor_overlap=_mean(fractions)))
    return dict(common_reliable_players=len(common), neighbors_per_player=k, pairs=pairs,
                mean_neighbor_overlap=_mean([pair["mean_neighbor_overlap"] for pair in pairs]),
                random_expected_overlap=k / (len(common) - 1))


def _geometry(row, metadata, minimum, destination, exposure_cache):
    ids, vectors, initial, vocabulary = _embedding_table(row["directory"])
    key = (str(Path(row["config"]["data_dir"]).resolve()), tuple(sorted(vocabulary.items())))
    if key not in exposure_cache:
        exposure_cache[key] = training_exposure(Path(key[0]), vocabulary)
    exposure = exposure_cache[key]
    _require(set(exposure) == set(ids), "Vector and training-exposure identities disagree")
    frame = pd.DataFrame(dict(player_id=ids,
        name=[metadata.get(player, {}).get("name", player) for player in ids],
        position=[metadata.get(player, {}).get("position", "Unknown") for player in ids],
        train_appearances=[exposure[player]["appearances"] for player in ids],
        train_minutes=[exposure[player]["minutes"] for player in ids], **vector_geometry(vectors, initial)))
    reliable = frame.train_appearances.to_numpy() >= minimum
    frame["reliable"] = reliable
    pca = pca_geometry(vectors, reliable) if reliable.sum() >= 2 else None
    coordinates = pca["coordinates"] if pca is not None else np.zeros((len(frame), 2))
    frame["pc1"], frame["pc2"] = coordinates[:, 0], coordinates[:, 1]
    neighbors = cosine_neighbors(vectors, reliable, count=5)
    anchors = [index for index, name in enumerate(frame.name) if name in ANCHOR_NAMES and reliable[index]]
    if not anchors:
        anchors = frame.loc[frame.reliable].nlargest(5, "train_appearances").index.tolist()
    named_neighbors = []
    for index in anchors:
        named_neighbors.append(dict(player_id=ids[index], name=frame.loc[index, "name"],
            position=frame.loc[index, "position"], train_appearances=int(frame.loc[index, "train_appearances"]),
            cosine_neighbors=[dict(player_id=ids[other], name=frame.loc[other, "name"],
                cosine_similarity=similarity) for other, similarity in neighbors.get(index, [])]))
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "players.csv", index=False)
    np.savez_compressed(destination / "vectors.npz", player_ids=np.asarray(ids), vectors=vectors,
                        initial_vectors=initial, reliable=reliable, pca_coordinates=coordinates)
    _write(destination / "neighbors.json", named_neighbors)
    corr = frame[["train_appearances", "norm"]].rank().corr().iloc[0, 1]
    geometry = dict(players=len(ids), dimensions=vectors.shape[1], reliable_players=int(reliable.sum()),
        norm_median=float(frame.norm.median()), initial_norm_median=float(frame.initial_norm.median()),
        update_norm_median=float(frame.update_norm.median()),
        norm_appearance_spearman=float(corr) if math.isfinite(corr) else None,
        effective_rank=pca["effective_rank"] if pca is not None else None,
        pca_two_dimension_variance=float(pca["explained_variance_ratio"][:2].sum()) if pca is not None else None,
        position_neighbor_agreement=position_neighbor_agreement(neighbors, frame.position.to_numpy()))
    return dict(seed=row["config"]["seed"], player_ids=ids, vectors=vectors, reliable=reliable,
                frame=frame, geometry=geometry, anchors=named_neighbors,
                artifacts=dict(players=str(destination / "players.csv"), vectors=str(destination / "vectors.npz"),
                               neighbors=str(destination / "neighbors.json")))


def _reference_summaries(reference_root):
    """Read only cached DEV diagnostics from prior fixed-statistics experiments."""
    if reference_root is None or not Path(reference_root).is_dir():
        return []
    groups = {}
    for path in sorted(Path(reference_root).glob("*/*/seed_*/embedding_diagnostics.json")):
        directory = path.parent
        config = _read(directory / "config.json")
        if config.get("experiment_name") not in {"baseline", "low_l2", "no_l2", "context_embeddings"}:
            continue
        diagnostic = _read(path)
        # No metrics.json/test fields are needed for this descriptive reference.
        original = diagnostic.get("original_dev")
        if original is None:
            continue
        groups.setdefault((config["split_policy"], config["experiment_name"]), []).append(
            dict(config=config, dev=original, diagnostics=diagnostic))
    return [identity_summary(rows) for _, rows in sorted(groups.items())]


def _plot(root, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(selected), 2, figsize=(12, 4.5 * len(selected)), squeeze=False)
    for index, row in enumerate(selected):
        frame, geometry = row["frame"], row["geometry"]
        axis = axes[index, 0]
        for position, group in frame.loc[frame.reliable].groupby("position"):
            axis.scatter(group.pc1, group.pc2, s=12, alpha=.6, label=position)
        for anchor_index, anchor in enumerate(row["anchors"][:6]):
            player = frame.loc[frame.player_id.eq(anchor["player_id"])].iloc[0]
            axis.annotate(player["name"], (player.pc1, player.pc2), fontsize=7,
                          xytext=(.02, .96 - .09 * anchor_index), textcoords="axes fraction",
                          arrowprops=dict(arrowstyle="-", linewidth=.5, color="#777"))
        variance = geometry["pca_two_dimension_variance"]
        title = f"{row['split_policy']}: {row['experiment_name']} (seed 42)"
        axis.set_title(title + (f"\nPCA retains {variance:.1%} of eligible variance" if variance is not None else ""), fontsize=10)
        axis.set_xlabel("PC1 (arbitrary axis)")
        axis.set_ylabel("PC2 (arbitrary axis)")
        axis.legend(fontsize=7)
        axis = axes[index, 1]
        axis.scatter(frame.train_appearances, frame.norm, s=10, alpha=.5)
        axis.set_xscale("log")
        axis.set_xlabel("Training stint appearances")
        axis.set_ylabel("Learned vector norm")
        axis.set_title(title + "\nMagnitude and exposure", fontsize=10)
        for axis in axes[index]:
            axis.grid(alpha=.15)
    figure.suptitle("ID-only player embeddings: descriptive geometry, not ability ratings")
    figure.tight_layout(rect=(0, 0, 1, .96))
    path = root / "embedding_geometry.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _fmt(value, style=".5f"):
    return format(value, style) if value is not None else "—"


def _markdown(summary):
    groups = summary["groups"]
    positive = sum(row["masked_dev_bce_delta_mean"] > 0 for row in groups)
    masked = [row["masked_dev_bce_delta_mean"] for row in groups]
    changes = [row["masked_dev_mean_absolute_score_change_mean"] for row in groups]
    finding = (f"Masking identities raises mean DEV BCE in **{positive} of {len(groups)} configurations** "
               f"(ΔBCE {min(masked):+.5f} to {max(masked):+.5f}); mean absolute home-credit score changes "
               f"range from {min(changes):.3f} to {max(changes):.3f}. This shows functional identity reliance "
               "in the frozen networks. The score remains close to the decision threshold for many stints, "
               "so a high decision-flip fraction can accompany a small score change.")
    lines = ["# ID-only learned player vectors", "",
        "These models learn one global player identity vector across six seasons. They use lineup IDs, actual stint duration, and optional pre-start game context; they receive no 507-feature player statistics. The target is home stint outcome credit (1 win, 0.5 tie, 0 loss).", "",
        finding, "",
        "## Identity reliance across three seeds", "",
        "Values are means across seed-specific DEV diagnostics; ± values are sample standard deviations across model seeds. Positive masking ΔBCE means replacing both lineups with OOV zero harms the frozen model. Shuffle results first average five fixed ID permutations within each fit, then average across fits. These interventions measure reliance and do not establish causal player effects.", "",
        "| Split | Configuration | DEV BCE | Median norm | Median displacement | Mask ΔBCE | Mask score change | Mask decision flips | Shuffle ΔBCE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["groups"]:
        lines.append(f"| {row['split_policy']} | {row['experiment_name']} | {row['dev_outcome_bce_mean']:.5f} ± {row['dev_outcome_bce_std']:.5f} | {row['median_norm_mean']:.4f} ± {row['median_norm_std']:.4f} | {row['median_displacement_mean']:.4f} | {row['masked_dev_bce_delta_mean']:+.5f} ± {row['masked_dev_bce_delta_std']:.5f} | {row['masked_dev_mean_absolute_score_change_mean']:.4f} | {row['masked_dev_decision_flips_mean']:.2%} | {_fmt(row['shuffled_dev_bce_delta_mean'])} |")
    lines += ["", "Larger norms or movement from initialization alone do not establish useful representations; use DEV loss and perturbation effects together. OOV zero has no player-statistics fallback in these ID-only networks. All-player masking is deliberately off distribution.", "",
        "## Cross-seed neighborhood stability", "",
        f"Cosine top-five neighbors are computed in the common cohort with at least {summary['min_appearances']} training appearances in every seed, excluding OOV and zero-norm vectors. Identity alignment uses saved NBA IDs rather than embedding row numbers. The chance column is expected fractional overlap for independent random neighbor sets of the same size.", "",
        "| Split | Configuration | Common players | Mean overlap | Chance overlap |", "| --- | --- | ---: | ---: | ---: |"]
    for row in summary["groups"]:
        overlap = row["cross_seed_neighbors"]
        lines.append(f"| {row['split_policy']} | {row['experiment_name']} | {overlap['common_reliable_players']} | {_fmt(overlap['mean_neighbor_overlap'], '.1%')} | {_fmt(overlap['random_expected_overlap'], '.1%')} |")
    lines += ["", "Independent orthogonal rotations do not change cosine neighbors, so raw coordinate axes are never compared across seeds. General learned basis changes and compensating encoder weights can alter cosine geometry without changing predictions. Low overlap alone does not prove a representation is useless; high overlap does not prove causal or basketball role similarity.", "",
        "## DEV-selected configurations, seed 42", "",
        "Each split chooses the configuration with lowest mean DEV BCE across the three seeds. Seed 42 was fixed in advance for descriptive PCA and named neighbors; it was not chosen for its performance. Latest recorded names/positions annotate the plots only and do not enter model fitting or selection.", "",
        "| Split | Configuration | Eligible players | Effective rank | PCA variance (2D) | Same-position neighbors | Random-position baseline |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["selected"]:
        geometry, position = row["geometry"], row["geometry"]["position_neighbor_agreement"]
        lines.append(f"| {row['split_policy']} | {row['experiment_name']} | {geometry['reliable_players']} | {_fmt(geometry['effective_rank'], '.2f')} | {_fmt(geometry['pca_two_dimension_variance'], '.1%')} | {_fmt(position['observed'], '.1%')} | {_fmt(position['random_same_cohort_baseline'], '.1%')} |")
    for row in summary["selected"]:
        lines += ["", f"### {row['split_policy']}: {row['experiment_name']}", "",
                  "| Player | Training appearances | Five cosine neighbors |", "| --- | ---: | --- |"]
        for anchor in row["anchors"]:
            names = "; ".join(f"{other['name']} ({other['cosine_similarity']:.2f})" for other in anchor["cosine_neighbors"])
            lines.append(f"| {anchor['name']} | {anchor['train_appearances']:,} | {names} |")
    if summary["prior_statistics_references"]:
        lines += ["", "## Prior models with fixed player statistics", "",
            "These references use earlier cached DEV diagnostics. Differences combine architecture/input changes and selection effects. Earlier same-season aggregate player statistics can contain future information, so their performance is a retrospective reference rather than a clean forecasting benchmark. The new ID-only model has no such statistics leakage; its actual duration is still known exposure, and shuffled stints can share games across splits.", "",
            "| Split | Prior configuration | L2 | DEV BCE | Median norm | Mask ΔBCE |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
        for row in summary["prior_statistics_references"]:
            lines.append(f"| {row['split_policy']} | {row['experiment_name']} | {row['embedding_l2']:.0e} | {row['dev_outcome_bce_mean']:.5f} | {row['median_norm_mean']:.4f} | {_fmt(row['masked_dev_bce_delta_mean'])} |")
    lines += ["", "## Interpretation limits", "",
        "- These vectors are conditional predictive associations, not a causal player rating, a ranking of player quality, or calibrated full-game win probabilities.",
        "- One global ID vector spans all six seasons; aging, roster changes, lineup collinearity, regularization, and training exposure affect it.",
        "- Geometry is descriptive. Exact-position agreement is compared with the same-cohort random baseline, not treated as a hypothesis test.",
        "- Training audit files supply exposure; only cached DEV metrics supply performance and selection. No test prediction arrays are read or used.",
        "", "[Geometry plots](embedding_geometry.png) · [Full JSON](EMBEDDINGS.json)", ""]
    return "\n".join(lines)


def run(run_root, raw_profiles=DEFAULT_PROFILES, min_appearances=100, reference_root=DEFAULT_REFERENCE):
    _require(isinstance(min_appearances, int) and not isinstance(min_appearances, bool) and min_appearances > 0,
             "min_appearances must be a positive integer")
    root = Path(run_root).resolve()
    rows, manifest = _discover(root)
    metadata = player_metadata(raw_profiles)
    exposure_cache, geometry_rows, grouped = {}, {}, {}
    for row in rows:
        config = row["config"]
        key = config["split_policy"], config["experiment_name"]
        grouped.setdefault(key, []).append(row)
        destination = root / "embedding_analysis" / Path(row["directory"]).relative_to(root)
        geometry_rows[(key[0], key[1], config["seed"])] = _geometry(
            row, metadata, min_appearances, destination, exposure_cache)
    groups = []
    for key, values in sorted(grouped.items()):
        group = identity_summary(values)
        group["cross_seed_neighbors"] = cross_seed_neighbors(
            [geometry_rows[(*key, value["config"]["seed"])] for value in values])
        groups.append(group)
    selected = []
    for policy in sorted({group["split_policy"] for group in groups}):
        best = min((group for group in groups if group["split_policy"] == policy),
                   key=lambda group: (group["dev_outcome_bce_mean"], group["experiment_name"]))
        record = geometry_rows[(policy, best["experiment_name"], 42)]
        selected.append(dict(split_policy=policy, experiment_name=best["experiment_name"], **record))
    plot = _plot(root, selected)
    exported_selected = [{key: value for key, value in row.items()
                          if key not in {"frame", "vectors", "reliable", "player_ids"}} for row in selected]
    per_run = [dict(split_policy=key[0], experiment_name=key[1], seed=key[2], geometry=row["geometry"],
                    artifacts=row["artifacts"]) for key, row in sorted(geometry_rows.items())]
    summary = dict(run_count=len(rows), min_appearances=min_appearances, groups=groups, runs=per_run,
        selected=exported_selected, selected_seed=42, selection="minimum mean DEV outcome BCE across model seeds",
        analysis_partition="dev", test_predictions_read=False, test_performance_used=False,
        uses_fixed_player_statistics=False, oov_geometry_excluded=True,
        metadata_scope="Latest names/positions are descriptive annotations only",
        prior_statistics_references=_reference_summaries(reference_root), geometry_plot=str(plot) if plot else None)
    _write(root / "EMBEDDINGS.json", summary)
    (root / "EMBEDDINGS.md").write_text(_markdown(summary))
    return dict(run_count=len(rows), results=str(root / "EMBEDDINGS.md"), json=str(root / "EMBEDDINGS.json"),
                geometry_plot=str(plot) if plot else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--raw-profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--min-appearances", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(run(args.run_root, args.raw_profiles, args.min_appearances), indent=2))


if __name__ == "__main__":
    main()
