"""Chronological context ridge and frozen player-type interactions for stints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.stints_model_improvements.data import CONTEXT_NAMES, _encode_context, _read_context_audit
from experiments.stints_ridge_pairs.data import (
    DEFAULT_DATA_DIR,
    check_audit_split_separation,
    load_feature_manifest,
    load_split,
)
from experiments.stints_ridge_pairs.ridge import DEFAULT_PENALTIES, crossfit_ridge, select_ridge
from experiments.stints_ridge_pairs.run import design_matrix, evaluate, paired_intervals


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"
DEFAULT_CONTEXT_OUTPUT = DEFAULT_OUTPUT / "context_ridge"
DEFAULT_TYPES_OUTPUT = DEFAULT_OUTPUT / "player_types"
DEFAULT_SEEDS = (42, 43)
TYPE_COUNT = 32
LINEUP_SIZE = 5
BATCH_ROWS = 2048
TEAM_FIRST, TEAM_SECOND = np.triu_indices(LINEUP_SIZE, k=1)
TYPE_FIRST, TYPE_SECOND = np.triu_indices(TYPE_COUNT)
OPPONENT_FIRST, OPPONENT_SECOND = np.triu_indices(TYPE_COUNT, k=1)


def load_pre_stint_context(data_dir, split):
    """Return the six validated starting-state features in prepared stint order."""
    name = split if isinstance(split, str) else split.split
    audit = _read_context_audit(data_dir, name)
    if not isinstance(split, str) and (
        not np.array_equal(audit.game_id.astype(str).to_numpy(), split.game_ids)
        or not np.array_equal(audit.stint_id.astype(str).to_numpy(), split.stint_ids)
    ):
        raise ValueError(f"{name}: pre-stint context and profile identities differ")
    return _encode_context(audit, name)


def load_context_offsets(output_dir, split, seed):
    """Load one set of frozen, row-aligned rates without opening other splits."""
    name = split if isinstance(split, str) else split.split
    if name not in {"train", "dev", "test"}:
        raise ValueError("Expected train, dev, or test for context ridge offsets")
    path = Path(output_dir) / f"seed_{seed}" / f"{name}_offsets.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    required = {"ridge_context_rate", "game_ids", "stint_ids", "margin", "duration_seconds"}
    required.add("fold" if name == "train" else "ridge_roster_rate")
    if not required <= values.keys():
        raise ValueError(f"{path}: missing context ridge offsets")
    count = len(values["margin"])
    if any(values[key].shape != (count,) for key in required):
        raise ValueError(f"{path}: inconsistent context ridge offsets")
    if not isinstance(split, str):
        for key in ("game_ids", "stint_ids", "margin", "duration_seconds"):
            if not np.array_equal(values[key], getattr(split, key)):
                raise ValueError(f"{path}: context ridge {key} differs from the requested split")
    return values


def _save_npz(path, **values):
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **values)
    pending.replace(path)


def _save_offsets(folder, split, context_rate, **extra):
    _save_npz(
        folder / f"{split.split}_offsets.npz", ridge_context_rate=context_rate.astype(np.float32),
        game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str), margin=split.margin,
        duration_seconds=split.duration_seconds, **extra,
    )


def _context_design(data_dir, split):
    return np.column_stack((design_matrix(split), load_pre_stint_context(data_dir, split)))


def fit_context_ridge(data_dir, output=DEFAULT_CONTEXT_OUTPUT, seeds=DEFAULT_SEEDS):
    data_dir, output = Path(data_dir), Path(output)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one distinct seed")
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    manifest = load_feature_manifest(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    folders = {seed: output / f"seed_{seed}" for seed in seeds}
    for folder in folders.values():
        folder.mkdir()

    print("Loading chronological train and development stints", flush=True)
    train, dev = (load_split(data_dir, name) for name in ("train", "dev"))
    train_design, dev_design = (_context_design(data_dir, split) for split in (train, dev))
    width = train.profiles.shape[-1]
    models = {}
    searches = {}
    for name, columns in (("ridge", slice(None, width)), ("ridge_context", slice(None))):
        models[name], searches[name] = select_ridge(
            train_design[:, columns], train.margin, train.minutes,
            dev_design[:, columns], dev.margin, dev.minutes,
        )
    roster, context = models.values()
    _save_npz(
        output / "coefficients.npz", roster_coef=roster.coef, roster_intercept=roster.intercept,
        context_coef=context.coef, context_intercept=context.intercept,
        feature_names=np.asarray([*manifest["feature_names"], *CONTEXT_NAMES]),
    )
    dev_context = context.predict_rate(dev_design).astype(np.float32)
    dev_roster = roster.predict_rate(dev_design[:, :width]).astype(np.float32)
    for seed, folder in folders.items():
        _save_offsets(folder, dev, dev_context, ridge_roster_rate=dev_roster)
    del dev_design
    fold_penalties = {}
    for seed, folder in folders.items():
        print(f"Cross-fitting context ridge within training games, seed {seed}", flush=True)
        rates, folds, fold_penalties[seed] = crossfit_ridge(
            train_design, train.margin, train.minutes, train.game_ids, seed=seed,
        )
        _save_offsets(folder, train, rates, fold=folds)
    del train_design

    check_audit_split_separation(data_dir)
    test = load_split(data_dir, "test")
    test_design = _context_design(data_dir, test)
    test_context = context.predict_rate(test_design).astype(np.float32)
    test_roster = roster.predict_rate(test_design[:, :width]).astype(np.float32)
    for folder in folders.values():
        _save_offsets(folder, test, test_context, ridge_roster_rate=test_roster)

    dev_predictions = {"ridge": dev.minutes * dev_roster, "ridge_context": dev.minutes * dev_context}
    test_predictions = {"ridge": test.minutes * test_roster, "ridge_context": test.minutes * test_context}
    metrics = {
        name: {part: evaluate(split, predictions[name], predictions["ridge"])
               for part, split, predictions in (("dev", dev, dev_predictions), ("test", test, test_predictions))}
        for name in models
    }
    results = dict(
        data_dir=str(data_dir.resolve()), feature_timing=manifest.get("feature_timing"),
        context_features=CONTEXT_NAMES, dev_losses=searches,
        penalties={name: model.penalty for name, model in models.items()}, fold_penalties=fold_penalties,
        splits={split.split: {"stints": len(split), "games": len(np.unique(split.game_ids))}
                for split in (train, dev, test)},
        metrics=metrics, paired_test_intervals=paired_intervals(test, test_predictions, seeds[0]),
    )
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Wrote frozen context ridge offsets and metrics to {output}", flush=True)
    return results


def _nearest(profiles, centers):
    distances = np.square(profiles).sum(axis=1, keepdims=True)
    distances = distances + np.square(centers).sum(axis=1) - 2.0 * (profiles @ centers.T)
    labels = distances.argmin(axis=1)
    return labels, distances[np.arange(len(profiles)), labels].clip(min=0)


def fit_type_codebook(profiles, seed=42, restarts=5, max_iterations=100):
    """Fit 32 K-means centroids using only unique prepared training profiles."""
    if len(profiles) < TYPE_COUNT or restarts < 1 or max_iterations < 1:
        raise ValueError("Codebook fitting needs at least 32 profiles and one initialization and iteration")
    random = np.random.default_rng(seed)
    candidates = []
    for _ in range(restarts):
        centers = np.empty((TYPE_COUNT, profiles.shape[1]), dtype=profiles.dtype)
        centers[0] = profiles[random.integers(len(profiles))]
        _, nearest = _nearest(profiles, centers[:1])
        for i in range(1, TYPE_COUNT):
            weights = nearest.astype(np.float64)
            total = weights.sum()
            if total == 0:
                raise ValueError("Need 32 distinct player profiles to fit the codebook")
            centers[i] = profiles[random.choice(len(profiles), p=weights / total)]
            _, distance = _nearest(profiles, centers[i:i + 1])
            nearest = np.minimum(nearest, distance)

        previous = np.full(len(profiles), -1)
        for _ in range(max_iterations):
            labels, distance = _nearest(profiles, centers)
            if np.array_equal(labels, previous):
                break
            counts = np.bincount(labels, minlength=TYPE_COUNT)
            populated = counts > 0
            centers.fill(0)
            np.add.at(centers, labels, profiles)
            centers[populated] /= counts[populated, None]
            if not populated.all():
                centers[~populated] = profiles[np.argsort(distance)[-(~populated).sum():]]
            previous = labels
        labels, distance = _nearest(profiles, centers)
        if np.unique(labels).size == TYPE_COUNT:
            candidates.append((float(distance.sum(dtype=np.float64)), centers))
    if not candidates:
        raise ValueError("K-means produced an empty player type in every restart")
    return min(candidates, key=lambda x: x[0])


def _pair_lookup(first, second):
    table = np.full((TYPE_COUNT, TYPE_COUNT), -1, dtype=np.int64)
    table[first, second] = table[second, first] = np.arange(len(first))
    return table


TEAM_LOOKUP = _pair_lookup(TYPE_FIRST, TYPE_SECOND)
OPPONENT_LOOKUP = _pair_lookup(OPPONENT_FIRST, OPPONENT_SECOND)
TEAM_WIDTH = len(TYPE_FIRST)
OPPONENT_WIDTH = len(OPPONENT_FIRST)
DESIGN_WIDTH = TYPE_COUNT + TEAM_WIDTH + OPPONENT_WIDTH


def _type_design(home, away):
    """Encode additive types and centered pair interactions in one design."""
    design = np.zeros((len(home), DESIGN_WIDTH), dtype=np.float32)
    rows = np.arange(len(home))[:, None]
    additive, teammate, opponent = np.split(design, [TYPE_COUNT, TYPE_COUNT + TEAM_WIDTH], axis=1)
    np.add.at(additive, (rows, home), 1.0 / LINEUP_SIZE)
    np.add.at(additive, (rows, away), -1.0 / LINEUP_SIZE)

    # Symmetric teammate counts from both orders, centered to remove type main effects.
    for teams, sign in ((home, 1.0), (away, -1.0)):
        first, second = teams[:, TEAM_FIRST], teams[:, TEAM_SECOND]
        weights = sign * (1.0 + (first == second)) / (LINEUP_SIZE * (LINEUP_SIZE - 1))
        np.add.at(teammate, (rows, TEAM_LOOKUP[first, second]), weights)
    teammate -= (additive[:, TYPE_FIRST] + additive[:, TYPE_SECOND]) / TYPE_COUNT
    teammate[:, TYPE_FIRST != TYPE_SECOND] *= np.sqrt(2.0)

    # Antisymmetric opponent counts, centered to remove a signed solo type effect.
    first, second = home[:, :, None], away[:, None, :]
    weight = np.sign(second - first) / (2 * LINEUP_SIZE**2)
    np.add.at(opponent, (rows[:, :, None], OPPONENT_LOOKUP[first, second]), weight)
    opponent -= (additive[:, OPPONENT_FIRST] - additive[:, OPPONENT_SECOND]) / (2 * TYPE_COUNT)
    opponent *= np.sqrt(2.0)
    return design


def _lineups(split, centers):
    types, _ = _nearest(split.profiles, centers)
    return types[split.home_index], types[split.away_index]


def _lineup_signatures(home, away):
    # Each type needs 5 bits. Preserve home/away roles and ignore within-team order.
    values = np.column_stack((np.sort(home, axis=1), np.sort(away, axis=1))).astype(np.uint64)
    return (values << (5 * np.arange(2 * LINEUP_SIZE, dtype=np.uint64))).sum(axis=1)


def _fit_type_candidates(train, lineups, rates, penalties):
    """Fit residual rate tables without altering the frozen ridge intercept."""
    duration = train.minutes.astype(np.float64)
    floor = np.sqrt(np.maximum(duration, 1.0))
    exposure = duration / floor
    target = (train.margin[:, None] - duration[:, None] * rates) / floor[:, None]
    gram = np.zeros((DESIGN_WIDTH, DESIGN_WIDTH))
    cross = np.zeros((DESIGN_WIDTH, target.shape[1]))
    for start in range(0, len(train), BATCH_ROWS):
        rows = slice(start, start + BATCH_ROWS)
        design = _type_design(lineups[0][rows], lineups[1][rows]) * exposure[rows, None]
        gram += design.T @ design
        cross += design.T @ target[rows]
    gram /= len(train)
    cross /= len(train)
    candidates = {}
    for name, width in (("type_additive", TYPE_COUNT), ("type_interactions", DESIGN_WIDTH)):
        eigenvalues, vectors = np.linalg.eigh(gram[:width, :width])
        denominators = np.asarray(penalties)[:, None, None] + eigenvalues.clip(min=0)[None, :, None]
        weights = (vectors.T @ cross[:width])[None, :, :] / denominators
        candidates[name] = vectors @ weights
    return candidates


def _type_predictions(split, lineups, rate, coefficients):
    """Apply selected corrections to the per-stint context ridge rates."""
    width = coefficients.shape[0]
    margins = np.empty(len(split), dtype=np.float32)
    minutes = split.minutes
    for start in range(0, len(split), BATCH_ROWS):
        rows = slice(start, start + BATCH_ROWS)
        design = _type_design(lineups[0][rows], lineups[1][rows])[:, :width]
        margins[rows] = minutes[rows] * (rate[rows] + design @ coefficients)
    return margins


def _select_type_penalties(dev, lineups, rates, candidates):
    minutes = dev.minutes[:, None, None].astype(np.float64)
    floored = np.sqrt(np.maximum(minutes, 1.0))
    losses = {name: np.zeros((len(coefs), rates.shape[1])) for name, coefs in candidates.items()}
    for start in range(0, len(dev), BATCH_ROWS):
        rows = slice(start, start + BATCH_ROWS)
        design = _type_design(lineups[0][rows], lineups[1][rows])
        for name, coefs in candidates.items():
            correction = (design[:, :coefs.shape[1]] @ coefs).transpose(1, 0, 2)
            margins = minutes[rows] * (rates[rows, None, :] + correction)
            errors = np.abs(dev.margin[rows, None, None] - margins) / floored[rows]
            quadratic = np.minimum(errors, 1.5)
            losses[name] += (0.5 * quadratic**2 + 1.5 * (errors - quadratic)).sum(axis=0)
    return {name: values / len(dev) for name, values in losses.items()}


def fit_player_types(data_dir, context_output=DEFAULT_CONTEXT_OUTPUT, output=DEFAULT_TYPES_OUTPUT,
                     seeds=DEFAULT_SEEDS):
    data_dir, context_output, output = map(Path, (data_dir, context_output, output))
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one distinct context ridge seed")
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    output.mkdir(parents=True, exist_ok=False)
    print("Loading stints and fitting the 32-type training codebook", flush=True)
    train, dev = (load_split(data_dir, name) for name in ("train", "dev"))
    inertia, centers = fit_type_codebook(train.profiles)
    train_types, dev_types = (_lineups(split, centers) for split in (train, dev))
    train_rates, dev_rates = (
        np.column_stack([load_context_offsets(context_output, split, seed)["ridge_context_rate"] for seed in seeds])
        for split in (train, dev)
    )
    penalties = DEFAULT_PENALTIES
    print("Fitting type main effects and centered pair tables", flush=True)
    candidates = _fit_type_candidates(train, train_types, train_rates, penalties)
    dev_losses = _select_type_penalties(dev, dev_types, dev_rates, candidates)
    selected = {name: values.argmin(axis=0) for name, values in dev_losses.items()}
    models = {
        name: {seed: coefs[selected[name][i], :, i] for i, seed in enumerate(seeds)}
        for name, coefs in candidates.items()
    }
    _save_npz(
        output / "type_codebook.npz", centers=centers,
        train_profile_counts=np.bincount(_nearest(train.profiles, centers)[0], minlength=TYPE_COUNT),
        feature_names=np.asarray(load_feature_manifest(data_dir)["feature_names"]),
    )
    for seed in seeds:
        _save_npz(output / f"coefficients_seed{seed}.npz", **{name: by_seed[seed] for name, by_seed in models.items()})
    check_audit_split_separation(data_dir)
    test = load_split(data_dir, "test")
    test_types = _lineups(test, centers)
    signatures = {name: _lineup_signatures(*lineups) for name, lineups in (
        ("train", train_types), ("dev", dev_types), ("test", test_types),
    )}
    unique_train = np.unique(signatures["train"])
    results = dict(
        data_dir=str(data_dir.resolve()), codebook_seed=42, codebook_inertia=inertia,
        training_profiles=len(train.profiles), total_types=TYPE_COUNT,
        repetition={name: dict(stints=len(values), unique=int(len(np.unique(values))),
                               seen_in_train=int(np.isin(values, unique_train).sum()))
                    for name, values in signatures.items()},
        unique_matchups_all_splits=int(len(np.unique(np.concatenate(list(signatures.values()))))),
        seeds={},
    )
    for i, seed in enumerate(seeds):
        seed_metrics = {}
        for split, lineups in ((dev, dev_types), (test, test_types)):
            offsets = load_context_offsets(context_output, split, seed)
            roster = offsets["ridge_roster_rate"] * split.minutes
            context = offsets["ridge_context_rate"] * split.minutes
            prediction = {"ridge": roster, "ridge_context": context}
            prediction.update({name: _type_predictions(split, lineups, offsets["ridge_context_rate"], by_seed[seed])
                               for name, by_seed in models.items()})
            seed_metrics[split.split] = {name: evaluate(split, values, roster) for name, values in prediction.items()}
            _save_npz(output / f"{split.split}_predictions_seed{seed}.npz", **prediction,
                      game_ids=split.game_ids.astype(str), stint_ids=split.stint_ids.astype(str),
                      margin=split.margin, duration_seconds=split.duration_seconds)
        intervals = paired_intervals(test, prediction, seed)
        # Shared report summarizes each arm against both ridge baselines. Include
        # the direct centered-pair versus additive-type comparison as well.
        direct = paired_intervals(test, {"ridge": prediction["type_additive"],
                                        "type_interactions": prediction["type_interactions"]}, seed)
        intervals["type_interactions_vs_type_additive"] = direct["type_interactions_vs_ridge"]
        results["seeds"][seed] = dict(
            selected_penalties={name: penalties[indices[i]] for name, indices in selected.items()},
            dev_penalty_losses={name: dict(zip(penalties, values[:, i].tolist()))
                                for name, values in dev_losses.items()},
            metrics=seed_metrics, paired_test_intervals=intervals,
        )
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Wrote player type comparisons to {output}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--player-types", action="store_true", help="Fit and compare additive and pair type tables")
    parser.add_argument("--context-offsets", type=Path, default=DEFAULT_CONTEXT_OUTPUT)
    args = parser.parse_args()
    if args.player_types:
        fit_player_types(args.data_dir, args.context_offsets, args.output_dir or DEFAULT_TYPES_OUTPUT, args.seeds)
    else:
        fit_context_ridge(args.data_dir, args.output_dir or DEFAULT_CONTEXT_OUTPUT, args.seeds)


if __name__ == "__main__":
    main()
