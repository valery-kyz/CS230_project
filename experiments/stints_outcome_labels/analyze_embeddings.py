"""Describe learned identities and measure DEV-only inference sensitivity.

Geometry is descriptive: identity vectors are not player ability ratings, and
coordinates can rotate with the downstream encoder. Masking/shuffling IDs at
inference is not a retrained no-embedding comparison or a causal intervention.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stints_outcome_embeddings_mpl"))

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = REPO / "project/data/raw_6seasons/profiles/profiles.parquet"
PLAYER_COLUMNS = [f"{side}_player_{slot}_id" for side in ("home", "away") for slot in range(1, 6)]
ANCHOR_NAMES = ("LeBron James", "Stephen Curry", "Kevin Durant", "Giannis Antetokounmpo",
                "Nikola Jokić", "Nikola Jokic", "Luka Dončić", "Luka Doncic", "Joel Embiid",
                "Rudy Gobert", "James Harden", "Draymond Green", "Trae Young")
PERMUTATION_SEEDS = (123, 124, 125, 126, 127)


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def identity_permutation(num_players, seed=123):
    """One reproducible bijection of known IDs; the OOV identity stays zero."""
    _require(isinstance(num_players, int) and not isinstance(num_players, bool) and num_players > 0,
             "num_players must be positive")
    result = np.arange(num_players, dtype=np.int32)
    result[1:] = np.random.default_rng(seed).permutation(result[1:])
    return result


def perturb_features(features, mode="original", permutation=None):
    """Preserve feature/exposure arrays and change only the two identity arrays."""
    _require(mode in {"original", "masked", "shuffled"}, "Unknown identity perturbation")
    changed = dict(features)
    for side in ("home", "away"):
        name = f"{side}_ids"
        ids = np.asarray(features[name])
        _require(ids.ndim == 2 and ids.shape[1] == 5 and ids.dtype.kind in "iu"
                 and np.all(ids >= 0), "Identity inputs must be nonnegative integer lineups")
        if mode == "masked":
            changed[name] = np.zeros_like(ids)
        elif mode == "shuffled":
            _require(permutation is not None, "A fixed permutation is required")
            _require(len(permutation) > int(ids.max(initial=0)), "Permutation does not cover all IDs")
            _require(permutation[0] == 0 and np.array_equal(np.sort(permutation), np.arange(len(permutation))),
                     "Identity permutation must be a bijection preserving OOV zero")
            changed[name] = np.asarray(permutation)[ids].astype(ids.dtype, copy=False)
    return changed


def vector_geometry(vectors, initial):
    """Per-player norms and movement, without treating magnitude as quality."""
    vectors, initial = np.asarray(vectors, np.float64), np.asarray(initial, np.float64)
    _require(vectors.ndim == 2 and vectors.shape == initial.shape and len(vectors) > 0
             and vectors.shape[1] > 0 and np.isfinite(vectors).all() and np.isfinite(initial).all(),
             "Require aligned finite nonempty embedding matrices")
    norms, initial_norms = np.linalg.norm(vectors, axis=1), np.linalg.norm(initial, axis=1)
    update = np.linalg.norm(vectors - initial, axis=1)
    return dict(norm=norms, initial_norm=initial_norms, update_norm=update,
                relative_update=update / np.maximum(initial_norms, 1e-12))


def pca_geometry(vectors, fit_mask=None):
    """Fit PCA on sufficiently observed training identities and project all rows."""
    vectors = np.asarray(vectors, np.float64)
    _require(vectors.ndim == 2 and len(vectors) > 0 and np.isfinite(vectors).all(),
             "PCA requires a finite nonempty matrix")
    fit_mask = np.ones(len(vectors), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    _require(fit_mask.shape == (len(vectors),) and fit_mask.sum() >= 2,
             "PCA requires at least two eligible players")
    fitted = vectors[fit_mask]
    center = fitted.mean(axis=0)
    _, singular, components = np.linalg.svd(fitted - center, full_matrices=False)
    # Pin arbitrary SVD signs for reproducible plots; axes still have no ability meaning.
    for component in components:
        if component[np.argmax(np.abs(component))] < 0:
            component *= -1
    energy = singular ** 2
    variance = energy / energy.sum() if energy.sum() > 0 else np.zeros_like(energy)
    weights = singular / singular.sum() if singular.sum() > 0 else np.zeros_like(singular)
    positive = weights > 0
    effective_rank = float(np.exp(-np.sum(weights[positive] * np.log(weights[positive])))) if positive.any() else 0.
    coordinates = np.zeros((len(vectors), 2), np.float64)
    dimensions = min(2, len(components))
    coordinates[:, :dimensions] = (vectors - center) @ components[:dimensions].T
    return dict(coordinates=coordinates, components=components, center=center,
                explained_variance_ratio=variance, singular_values=singular,
                effective_rank=effective_rank)


def cosine_neighbors(vectors, eligible=None, count=5):
    """Return neighbor row indices, excluding self, OOV (caller), and zero vectors."""
    vectors = np.asarray(vectors, np.float64)
    _require(vectors.ndim == 2 and np.isfinite(vectors).all(), "Invalid embedding matrix")
    norms = np.linalg.norm(vectors, axis=1)
    eligible = np.ones(len(vectors), bool) if eligible is None else np.asarray(eligible, bool)
    _require(eligible.shape == (len(vectors),), "Invalid neighbor eligibility mask")
    indices = np.flatnonzero(eligible & (norms > 1e-10))
    normalized = vectors[indices] / norms[indices, None]
    similarity = normalized @ normalized.T
    result = {}
    for row, index in enumerate(indices):
        candidates = np.flatnonzero(indices != index)
        ranked = sorted(candidates, key=lambda candidate: (-float(similarity[row, candidate]), int(indices[candidate])))
        result[int(index)] = [(int(indices[candidate]), float(similarity[row, candidate]))
                              for candidate in ranked[:count]]
    return result


def _spearman(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(pd.Series(left).rank(method="average").corr(pd.Series(right).rank(method="average")))


def position_neighbor_agreement(neighbors, positions):
    """Descriptive exact-position agreement and the same-cohort random baseline."""
    positions = np.asarray(positions).astype(str)
    eligible = [index for index in neighbors if positions[index] != "Unknown"]
    comparisons = [(positions[index] == positions[neighbor]) for index in eligible
                   for neighbor, _ in neighbors[index] if positions[neighbor] != "Unknown"]
    labels, counts = np.unique(positions[eligible], return_counts=True)
    count = len(eligible)
    baseline = float(np.sum(counts * (counts - 1)) / (count * (count - 1))) if count >= 2 else None
    return dict(comparisons=len(comparisons),
                observed=float(np.mean(comparisons)) if comparisons else None,
                random_same_cohort_baseline=baseline)


def training_exposure(directory, vocabulary):
    """Read appearances and minutes from the training audit only."""
    audit = pd.read_parquet(Path(directory) / "train_audit.parquet", columns=[*PLAYER_COLUMNS, "duration_seconds"])
    ids = audit[PLAYER_COLUMNS].to_numpy(np.int64)
    minutes = audit.duration_seconds.to_numpy(np.float64) / 60.
    _require(np.all(ids > 0) and np.isfinite(minutes).all() and np.all(minutes > 0), "Invalid training exposure")
    flat_ids = ids.ravel()
    unique, count = np.unique(flat_ids, return_counts=True)
    _require({str(player) for player in unique} == set(vocabulary),
             "Saved vocabulary must equal the training audit's player identities")
    minutes_by_player = pd.DataFrame(dict(player_id=flat_ids, minutes=np.repeat(minutes, 10))).groupby("player_id").minutes.sum()
    return {str(player): dict(appearances=int(observed), minutes=float(minutes_by_player.loc[player]))
            for player, observed in zip(unique, count)}


def player_metadata(path):
    """Use latest recorded names/positions for descriptive annotation only."""
    path = Path(path)
    if not path.is_file():
        return {}
    import pyarrow.parquet as pq
    available = set(pq.read_schema(path).names)
    columns = [name for name in ("player_id", "player_name", "season", "season_type", "POSITION_G", "POSITION_F", "POSITION_C")
               if name in available]
    _require("player_id" in columns, "Profile metadata requires player_id")
    frame = pd.read_parquet(path, columns=columns)
    order = [name for name in ("season", "season_type") if name in frame]
    if order:
        frame = frame.sort_values(order, kind="stable")
    result = {}
    for _, row in frame.drop_duplicates("player_id", keep="last").iterrows():
        position = "/".join(flag for flag in ("G", "F", "C")
                            if pd.notna(row.get(f"POSITION_{flag}")) and float(row[f"POSITION_{flag}"]) > 0)
        player = str(int(row.player_id))
        name = row.get("player_name", player)
        result[player] = dict(name=str(name) if pd.notna(name) else player, position=position or "Unknown")
    return result


def _predict(network, features, batch_size, mode="original", permutation=None):
    values = []
    for start in range(0, len(features["minutes"]), batch_size):
        batch = {key: value[start:start + batch_size] for key, value in features.items()}
        values.append(np.asarray(network(perturb_features(batch, mode, permutation), training=False)).reshape(-1))
    score = np.concatenate(values)
    _require(np.isfinite(score).all() and np.all((score >= 0) & (score <= 1)), "Invalid outcome score")
    return score


def summarize_perturbations(records):
    """Average repeated diagnostics, retaining the same cohort counts and ranges."""
    _require(bool(records), "Require at least one perturbation result")
    mean_metrics = {}
    for key in records[0]["metrics"]:
        values = [record["metrics"][key] for record in records]
        if all(value is None for value in values):
            mean_metrics[key] = None
        elif key in {"examples", "non_tied_examples", "tied_examples"}:
            _require(len(set(values)) == 1, "Perturbation cohorts must match")
            mean_metrics[key] = values[0]
        else:
            _require(all(value is not None and math.isfinite(value) for value in values),
                     "Perturbation metrics must be consistently finite")
            mean_metrics[key] = float(np.mean(values))
    result = dict(metrics=mean_metrics)
    for key in ("mean_absolute_score_change", "maximum_absolute_score_change", "decision_flip_fraction"):
        result[key] = float(np.mean([record[key] for record in records]))
    result["repeat_count"] = len(records)
    result["metric_ranges"] = {}
    for key in ("outcome_bce", "non_tie_accuracy"):
        values = [record["metrics"][key] for record in records if record["metrics"].get(key) is not None]
        result["metric_ranges"][key] = dict(min=float(min(values)), max=float(max(values))) if values else None
    return result


def _dev_sensitivity(directory, config, vocabulary, network, output):
    from experiments.stints_shared_mlp.data import load_split
    from .metrics import score_metrics
    split = load_split(config["data_dir"], "dev", vocabulary, config["model_config"]["feature_count"])
    with np.load(directory / "dev_predictions.npz", allow_pickle=False) as saved:
        _require(np.array_equal(saved["game_ids"].astype(str), split.game_ids.astype(str))
                 and np.array_equal(saved["stint_ids"].astype(str), split.stint_ids.astype(str))
                 and np.array_equal(saved["points"], split.target), "Saved dev predictions differ from source identities/labels")
        reference = np.asarray(saved["score"]).reshape(-1)
    batch_size = config.get("batch_size", 2024)
    original = _predict(network, split.features, batch_size)
    _require(np.allclose(original, reference, rtol=1e-6, atol=1e-7), "Restored dev scores differ from saved checkpoint")
    modes = {"original": original,
             "masked": _predict(network, split.features, batch_size, "masked")}
    permutations = np.asarray([identity_permutation(len(vocabulary) + 1, seed) for seed in PERMUTATION_SEEDS])
    for seed, permutation in zip(PERMUTATION_SEEDS, permutations):
        modes[f"shuffled_seed{seed}"] = _predict(network, split.features, batch_size, "shuffled", permutation)
    result = {}
    for name, score in modes.items():
        result[name] = dict(metrics=score_metrics(split.target, score),
                            mean_absolute_score_change=float(np.mean(np.abs(score - original))),
                            maximum_absolute_score_change=float(np.max(np.abs(score - original))),
                            decision_flip_fraction=float(np.mean(np.sign(score - .5) != np.sign(original - .5))))
    result["shuffled"] = summarize_perturbations([result[f"shuffled_seed{seed}"] for seed in PERMUTATION_SEEDS])
    result["oov_slots"] = int(sum(np.count_nonzero(split.features[f"{side}_ids"] == 0) for side in ("home", "away")))
    result["oov_stints"] = int(np.count_nonzero(np.any(split.features["home_ids"] == 0, axis=1)
                                               | np.any(split.features["away_ids"] == 0, axis=1)))
    np.savez_compressed(output / "dev_identity_perturbations.npz", **modes, points=split.target,
                        game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str),
                        permutation_seeds=np.asarray(PERMUTATION_SEEDS), permutations=permutations)
    del split
    return result


def _anchors(frame):
    eligible = frame.loc[frame.reliable & frame.norm.gt(1e-10)]
    selected = []
    for name in ANCHOR_NAMES:
        matching = eligible.index[eligible.name.eq(name)].tolist()
        if matching and matching[0] not in selected:
            selected.append(matching[0])
        if len(selected) == 10:
            break
    for index in eligible.sort_values("train_appearances", ascending=False).index:
        if len(selected) == 10:
            break
        if index not in selected:
            selected.append(index)
    return selected


def _run_geometry(directory, config, vocabulary, network, metadata, minimum, destination):
    table = np.asarray(network.get_layer("player_embeddings").get_weights()[0], np.float64)
    initial = np.load(directory / "initial_embeddings.npy", allow_pickle=False).astype(np.float64)
    _require(table.shape == initial.shape and table.shape[0] == len(vocabulary) + 1,
             "Initial and learned tables must align with the vocabulary and OOV row")
    ordered = sorted(vocabulary, key=lambda player: vocabulary[player])
    _require([vocabulary[player] for player in ordered] == list(range(1, len(ordered) + 1)), "Invalid vocabulary indices")
    vectors, initial_known = table[1:], initial[1:]
    geometry = vector_geometry(vectors, initial_known)
    exposure = training_exposure(config["data_dir"], vocabulary)
    frame = pd.DataFrame(dict(player_id=ordered,
        name=[metadata.get(player, {}).get("name", player) for player in ordered],
        position=[metadata.get(player, {}).get("position", "Unknown") for player in ordered],
        train_appearances=[exposure[player]["appearances"] for player in ordered],
        train_minutes=[exposure[player]["minutes"] for player in ordered], **geometry))
    frame["reliable"] = frame.train_appearances.ge(minimum)
    reliable = frame.reliable.to_numpy()
    _require(reliable.sum() >= 2, "At least two players must satisfy min_appearances")
    pca = pca_geometry(vectors, reliable)
    frame["pc1"], frame["pc2"] = pca["coordinates"].T
    for dim in range(vectors.shape[1]):
        frame[f"embedding_{dim}"] = vectors[:, dim]
        frame[f"initial_{dim}"] = initial_known[:, dim]
    frame.to_csv(destination / "players.csv", index=False)
    np.savez_compressed(destination / "vectors.npz", player_ids=np.asarray(ordered), vectors=vectors,
                        initial_vectors=initial_known, train_appearances=frame.train_appearances.to_numpy(),
                        train_minutes=frame.train_minutes.to_numpy(), coordinates=pca["coordinates"],
                        explained_variance_ratio=pca["explained_variance_ratio"],
                        singular_values=pca["singular_values"], reliable=reliable)
    neighbors = cosine_neighbors(vectors, reliable, 5)
    anchor_records = []
    for index in _anchors(frame):
        row = frame.loc[index]
        candidates = [candidate for candidate in np.flatnonzero(reliable) if candidate != index]
        ranked_euclidean = sorted(candidates, key=lambda candidate: (float(np.linalg.norm(vectors[index] - vectors[candidate])), int(candidate)))[:5]
        describe = lambda candidate: dict(player_id=str(frame.loc[candidate, "player_id"]),
                                          name=str(frame.loc[candidate, "name"]),
                                          position=str(frame.loc[candidate, "position"]),
                                          train_appearances=int(frame.loc[candidate, "train_appearances"]))
        anchor_records.append(dict(player_id=str(row.player_id), name=str(row["name"]), position=str(row.position),
            norm=float(row.norm), train_appearances=int(row.train_appearances),
            cosine_neighbors=[describe(candidate) | dict(cosine_similarity=similarity) for candidate, similarity in neighbors.get(index, [])],
            euclidean_neighbors=[describe(candidate) | dict(distance=float(np.linalg.norm(vectors[index] - vectors[candidate])))
                                 for candidate in ranked_euclidean]))
    _write(destination / "neighbors.json", anchor_records)
    known_summary = dict(players=len(frame), dimensions=vectors.shape[1], reliable_players=int(reliable.sum()),
        min_appearances=minimum, norm_median=float(frame.norm.median()), norm_p10=float(frame.norm.quantile(.1)),
        norm_p90=float(frame.norm.quantile(.9)), initial_norm_median=float(frame.initial_norm.median()),
        update_norm_median=float(frame.update_norm.median()), relative_update_median=float(frame.relative_update.median()),
        near_zero_players=int(frame.norm.lt(1e-8).sum()),
        norm_appearance_spearman=_spearman(frame.train_appearances, frame.norm),
        update_appearance_spearman=_spearman(frame.train_appearances, frame.update_norm),
        effective_rank=pca["effective_rank"],
        pca_explained_variance_ratio=pca["explained_variance_ratio"].tolist(),
        pca_two_dimension_variance=float(pca["explained_variance_ratio"][:2].sum()),
        position_neighbor_agreement=position_neighbor_agreement(neighbors, frame.position.to_numpy()))
    return known_summary, anchor_records, frame, vectors


def _plot(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    figure, axes = plt.subplots(len(rows), 3, figsize=(17, 4.1 * len(rows)), squeeze=False)
    for row_index, row in enumerate(rows):
        frame = row["frame"]
        selected = frame.loc[frame.reliable]
        axis = axes[row_index, 0]
        for position, group in selected.groupby("position", sort=True):
            axis.scatter(group.pc1, group.pc2, s=12, alpha=.6, label=position)
        for label_index, index in enumerate(_anchors(frame)[:6]):
            anchor = frame.loc[index]
            side = label_index // 3
            axis.annotate(anchor["name"], (anchor.pc1, anchor.pc2), fontsize=7,
                          xytext=(.02 if side == 0 else .98, .95 - .1 * (label_index % 3)),
                          textcoords="axes fraction", ha="left" if side == 0 else "right", va="top",
                          arrowprops=dict(arrowstyle="-", color="#737373", linewidth=.55, alpha=.7),
                          bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=1.))
        fraction = row["geometry"]["pca_two_dimension_variance"]
        axis.set_title(f"{row['name']}\nPCA: {fraction:.1%} of eligible-player variance", fontsize=10)
        axis.set_xlabel("PC1 (arbitrary axis)")
        axis.set_ylabel("PC2 (arbitrary axis)")
        axis.legend(fontsize=6, loc="lower left")
        for dimension in (axis.xaxis, axis.yaxis):
            dimension.set_major_locator(MaxNLocator(nbins=5))
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            dimension.set_major_formatter(formatter)
        for column, field, label in ((1, "norm", "Learned vector norm"), (2, "update_norm", "Distance from initialization")):
            axis = axes[row_index, column]
            axis.scatter(frame.train_appearances, frame[field], s=10, alpha=.45, color="#2563eb")
            axis.axvline(row["geometry"]["min_appearances"], color="#6b7280", linestyle="--", linewidth=.8)
            axis.set_xscale("log")
            axis.set_xlabel("Training stint appearances (log scale)")
            axis.set_ylabel(label)
            axis.set_title(f"{row['name']}\n{label}", fontsize=10)
        for axis in axes[row_index]:
            axis.grid(alpha=.15)
    figure.suptitle("Player identity embeddings: descriptive geometry, not ability rankings", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .975))
    path = root / "embedding_geometry.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _metric(metrics, key):
    alternatives = {"outcome_bce": ("outcome_bce", "bce"),
                    "non_tie_accuracy": ("non_tie_accuracy", "non_tied_accuracy", "non_tied_direction_accuracy")}
    for candidate in alternatives.get(key, (key,)):
        if candidate in metrics:
            return metrics[candidate]
    raise ValueError(f"Score metrics are missing {key}")


def _neighbor_overlap(rows):
    results = []
    policies = sorted({row["policy"] for row in rows})
    for policy in policies:
        selected = [row for row in rows if row["policy"] == policy]
        if len(selected) != 2:
            continue
        left, right = sorted(selected, key=lambda row: row["kind"])
        left_ids = {str(player): index for index, player in enumerate(left["frame"].player_id)}
        right_ids = {str(player): index for index, player in enumerate(right["frame"].player_id)}
        common = sorted({player for player, index in left_ids.items() if left["frame"].loc[index, "reliable"]}
                        & {player for player, index in right_ids.items() if right["frame"].loc[index, "reliable"]}, key=int)
        if len(common) < 3:
            continue
        matrices = [row["vectors"][[lookup[player] for player in common]]
                    for row, lookup in ((left, left_ids), (right, right_ids))]
        neighbors = [cosine_neighbors(matrix, count=min(5, len(common) - 1)) for matrix in matrices]
        overlaps = []
        for index in range(len(common)):
            sets = [{neighbor for neighbor, _ in mapping.get(index, [])} for mapping in neighbors]
            if sets[0] and sets[1]:
                overlaps.append(len(sets[0] & sets[1]) / min(len(sets[0]), len(sets[1])))
        results.append(dict(split_policy=policy, players=len(common), neighbors_per_player=min(5, len(common) - 1),
                            mean_neighbor_overlap=float(np.mean(overlaps)) if overlaps else None))
    return results


def _markdown(summary):
    shrinkage = [1. - row["geometry"]["norm_median"] / row["geometry"]["initial_norm_median"]
                 for row in summary["runs"] if row["geometry"]["initial_norm_median"] > 0]
    diagnostic_rows = [(row["dev_sensitivity"][mode], row["dev_sensitivity"]["original"])
                       for row in summary["runs"] for mode in ("masked", "shuffled")]
    largest_bce_change = max(abs(_metric(changed["metrics"], "outcome_bce")
                                 - _metric(original["metrics"], "outcome_bce"))
                             for changed, original in diagnostic_rows)
    largest_flip = max(changed["decision_flip_fraction"] for changed, _ in diagnostic_rows)
    shrinkage_text = (f"{min(shrinkage):.1%}–{max(shrinkage):.1%}" if shrinkage else "unavailable")
    tiny_effect = largest_bce_change < 1e-5 and largest_flip < .001
    headline = ("The frozen models nearly ignore player identity in these runs." if tiny_effect else
                "Identity perturbations affect these frozen models; their magnitude is reported below.")
    overlap = [row["mean_neighbor_overlap"] for row in summary["cross_label_neighbor_overlap"]
               if row["mean_neighbor_overlap"] is not None]
    role_gaps = [abs(position["observed"] - position["random_same_cohort_baseline"])
                 for row in summary["runs"]
                 for position in [row["geometry"]["position_neighbor_agreement"]]
                 if position["observed"] is not None and position["random_same_cohort_baseline"] is not None]
    neighborhood = (f"Top-five neighbor overlap between label kinds averages {np.mean(overlap):.1%}. " if overlap else "")
    if overlap and role_gaps and max(overlap) < .05 and max(role_gaps) < .05:
        neighborhood += "Position neighborhoods are close to their random-pairing baselines; these analyses do not reveal stable basketball role groups. "
    neighborhood += "Neighbor similarity does not establish player ability or causal contribution."
    lines = ["# Learned player identity vectors", "",
        f"**{headline}** Masking IDs or averaging the five shuffled-ID diagnostics changes dev outcome BCE by at most **{largest_bce_change:.2g}**, with at most **{largest_flip:.3%}** of stint decisions flipping. Median vector norms are **{shrinkage_text} lower** than their initialized medians.", "",
        ("Large shrinkage is consistent with L2 regularization dominating this identity path, but that cause is unproven without a regularization ablation. "
         if shrinkage and min(shrinkage) > .5 else "L2 regularization may influence the identity path. ")
        + neighborhood + " These frozen-network diagnostics are not proof that embeddings cannot help after retraining.", "",
        "This analysis describes learned 8-dimensional identity vectors and checks whether the frozen models use them. Names/positions are descriptive annotations from the latest recorded profile only. They do not enter this analysis's model fitting or checkpoint selection.", "",
        "## Geometry and training exposure", "",
        "OOV row zero is masked by the network and excluded. Reliable-player PCA and nearest neighbors require the fixed minimum number of training stint appearances shown below. Vector magnitudes are not player ability ratings.", "",
        "| Run | Players | Eligible players | Median norm | Median update | Effective rank | PCA variance (2D) | Norm/exposure Spearman |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["runs"]:
        geometry = row["geometry"]
        correlation = geometry["norm_appearance_spearman"]
        corr = f"{correlation:.3f}" if correlation is not None else "—"
        lines.append(f"| {row['name']} | {geometry['players']} | {geometry['reliable_players']} | {geometry['norm_median']:.4f} | {geometry['update_norm_median']:.4f} | {geometry['effective_rank']:.2f} | {geometry['pca_two_dimension_variance']:.1%} | {corr} |")
    lines += ["", f"Eligibility threshold: **{summary['min_appearances']} training appearances**. Effective rank is entropy rank using normalized singular values of the centered eligible-player matrix. Updates are Euclidean distance from each run's saved initialization.", "",
        "## DEV-only identity sensitivity", "",
        "Both identity arrays are masked to OOV zero, or passed through five predeclared bijections of known player IDs (seeds 123–127, OOV stays zero). Fixed player statistics and duration remain exactly unchanged. Original predictions are verified against saved dev predictions before perturbation. Shuffled rows report the mean of the five separate diagnostics, not an ensemble prediction.", "",
        "| Run | Identity input | Common outcome BCE | Non-tied accuracy | Mean score change | Decision flips |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary["runs"]:
        for mode in ("original", "masked", "shuffled"):
            sensitivity = row["dev_sensitivity"][mode]
            metrics = sensitivity["metrics"]
            accuracy = _metric(metrics, "non_tie_accuracy")
            accuracy = f"{accuracy:.2%}" if accuracy is not None else "—"
            lines.append(f"| {row['name']} | {mode} | {_metric(metrics, 'outcome_bce'):.5f} | {accuracy} | {sensitivity['mean_absolute_score_change']:.5f} | {sensitivity['decision_flip_fraction']:.2%} |")
    lines += ["", "A small perturbation effect indicates little reliance on identity in that frozen model. A degradation indicates reliance, but does not establish that embeddings outperform a retrained model without identity. Identity shuffling breaks the relationship between a player's fixed statistics and their ID, so it is an off-distribution diagnostic.", "",
        "Five-shuffle ranges:", "", "| Run | Outcome BCE range | Non-tied accuracy range |", "| --- | ---: | ---: |"]
    for row in summary["runs"]:
        ranges = row["dev_sensitivity"]["shuffled"]["metric_ranges"]
        bce, accuracy = ranges["outcome_bce"], ranges["non_tie_accuracy"]
        accuracy_text = f"{accuracy['min']:.2%}–{accuracy['max']:.2%}" if accuracy is not None else "—"
        lines.append(f"| {row['name']} | {bce['min']:.5f}–{bce['max']:.5f} | {accuracy_text} |")
    lines += ["",
        "## Nearest neighbors", "",
        "Cosine neighbors are among eligible nonzero vectors. They describe the residual identity representation after accounting for the fixed statistics; similarity does not establish similar basketball roles or ability. Euclidean neighbors and full vectors are available in per-run artifacts.", "",
        "Descriptive exact-position agreement uses latest recorded G/F/C annotations; its baseline is random pairing among the same eligible players. It is not a clustering-quality test or a causal result.", "",
        "| Run | Neighbors with same recorded position | Random pairing baseline |", "| --- | ---: | ---: |"]
    for row in summary["runs"]:
        position = row["geometry"]["position_neighbor_agreement"]
        observed = f"{position['observed']:.1%}" if position["observed"] is not None else "—"
        baseline = f"{position['random_same_cohort_baseline']:.1%}" if position["random_same_cohort_baseline"] is not None else "—"
        lines.append(f"| {row['name']} | {observed} | {baseline} |")
    for row in summary["runs"]:
        lines += ["", f"### {row['name']}", "", "| Player | Recorded position | Training appearances | Five cosine neighbors |", "| --- | --- | ---: | --- |"]
        for anchor in row["anchors"]:
            neighbors = "; ".join(f"{neighbor['name']} ({neighbor['cosine_similarity']:.2f})" for neighbor in anchor["cosine_neighbors"])
            lines.append(f"| {anchor['name']} | {anchor['position']} | {anchor['train_appearances']:,} | {neighbors} |")
    if summary["cross_label_neighbor_overlap"]:
        lines += ["", "## Neighborhood consistency between targets", "",
                  "Raw coordinate directions are not compared across separately trained models. The following compares top-five cosine neighbor identities in the common reliable-player set; shared initialization also contributes to consistency.", "",
                  "| Split policy | Common players | Mean top-five overlap |", "| --- | ---: | ---: |"]
        for row in summary["cross_label_neighbor_overlap"]:
            value = row["mean_neighbor_overlap"]
            lines.append(f"| {row['split_policy']} | {row['players']} | {value:.1%} |" if value is not None else
                         f"| {row['split_policy']} | {row['players']} | — |")
    lines += ["", "## Interpretation limits", "",
        "- The analysis uses training-only exposure counts and DEV-only prediction perturbations. It does not inspect test predictions or tune the models.",
        "- A single vector represents a player across six seasons. These coordinates do not isolate season-specific ability, teammate effects, or causal player contributions.",
        "- L2 regularization, appearance frequency, shared fixed statistics, lineup collinearity, and initialization all influence vector magnitude and neighborhoods.",
        "- Movement from initialization can be caused by L2 shrinkage alone. A nonzero vector or a large update does not establish useful learned identity information.",
        "- A clean test of incremental predictive value requires retraining the same network with identity disabled under matching splits, seeds, and selection rules.",
        "", "[Geometry plots](embedding_geometry.png) · [Complete analysis](EMBEDDINGS.json)", ""]
    return "\n".join(lines)


def run(run_root, raw_profiles=DEFAULT_PROFILES, min_appearances=100):
    """Analyze every completed soft/outcome run without modifying checkpoints."""
    _require(isinstance(min_appearances, int) and not isinstance(min_appearances, bool) and min_appearances > 0,
             "min_appearances must be a positive integer")
    import keras
    from . import model as _registered_model  # Register safe custom layers.
    root = Path(run_root).resolve()
    _require(root.is_dir(), "Run root does not exist")
    metadata = player_metadata(raw_profiles)
    rows = []
    for config_path in sorted(root.glob("*/*/config.json")):
        directory, config = config_path.parent, _read(config_path)
        kind = config.get("label_kind", config.get("target_kind", directory.name))
        if kind not in {"soft", "outcome"}:
            continue
        _require((directory / "metrics.json").is_file() and (directory / "best.keras").is_file()
                 and (directory / "initial_embeddings.npy").is_file(),
                 f"Missing completed model/initialization for {directory}")
        vocabulary = _read(directory / "vocabulary.json")
        destination = root / "embedding_analysis" / directory.parent.name / directory.name
        destination.mkdir(parents=True, exist_ok=True)
        network = keras.models.load_model(directory / "best.keras")
        geometry, anchors, frame, vectors = _run_geometry(directory, config, vocabulary, network, metadata,
                                                         min_appearances, destination)
        sensitivity = _dev_sensitivity(directory, config, vocabulary, network, destination)
        row = dict(name=str(directory.relative_to(root)), policy=config.get("split_policy", directory.parent.name),
                   kind=kind, geometry=geometry, anchors=anchors, dev_sensitivity=sensitivity,
                   artifacts=dict(players=str(destination / "players.csv"), vectors=str(destination / "vectors.npz"),
                                  neighbors=str(destination / "neighbors.json"),
                                  perturbations=str(destination / "dev_identity_perturbations.npz")), frame=frame, vectors=vectors)
        rows.append(row)
        del network
        keras.backend.clear_session()
        gc.collect()
    _require(bool(rows), "No completed soft/outcome models found")
    plot = _plot(root, rows)
    summary = dict(run_count=len(rows), min_appearances=min_appearances, analysis_partition="dev",
        perturbation_seeds=list(PERMUTATION_SEEDS), retrained_embedding_ablation=False, oov_geometry_excluded=True,
        metadata_scope="Latest recorded name/position for descriptive annotation only",
        raw_profiles=str(Path(raw_profiles).resolve()),
        runs=[{key: value for key, value in row.items() if key not in {"frame", "vectors"}} for row in rows],
        cross_label_neighbor_overlap=_neighbor_overlap(rows), geometry_plot=str(plot))
    _write(root / "EMBEDDINGS.json", summary)
    (root / "EMBEDDINGS.md").write_text(_markdown(summary))
    return dict(run_count=len(rows), results=str(root / "EMBEDDINGS.md"), json=str(root / "EMBEDDINGS.json"),
                geometry_plot=str(plot), runs=summary["runs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--raw-profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--min-appearances", type=int, default=100)
    args = parser.parse_args()
    result = run(args.run_root, args.raw_profiles, args.min_appearances)
    print(json.dumps({key: value for key, value in result.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
