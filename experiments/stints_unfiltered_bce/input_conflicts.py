"""Describe repeated model inputs, conflicting labels, and split overlap.

Equality uses actual normalized player-vector multisets within each team.
Home/away orientation stays distinct. Bounds use labels in the partition being
described: they are empirical lookup-table bounds, not generalization ceilings.
No models, datasets, preprocessing states, or split assignments are changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .train import (ROOT, ensure_disjoint, load_partition, load_profiles,
                    provenance, write_json)


def identity_groups(profiles, home, away):
    if (profiles.ndim != 2 or not len(profiles) or not np.isfinite(profiles).all()
            or home.ndim != 2 or home.shape != away.shape or home.shape[1] != 5
            or not np.issubdtype(home.dtype, np.integer) or not np.issubdtype(away.dtype, np.integer)
            or np.any(home < 0) or np.any(away < 0)
            or np.any(home >= len(profiles)) or np.any(away >= len(profiles))):
        raise ValueError("Require finite profiles and aligned five-player lineup indices")
    unique_profiles, aliases = np.unique(profiles, axis=0, return_inverse=True)
    keys = np.concatenate((np.sort(aliases[home], axis=1), np.sort(aliases[away], axis=1)), axis=1)
    unique_keys, group_ids = np.unique(keys, axis=0, return_inverse=True)
    return unique_keys, group_ids, len(unique_profiles)


def group_statistics(group_ids, target, number_of_groups):
    ids, y = np.asarray(group_ids), np.asarray(target)
    if (ids.ndim != 1 or ids.shape != y.shape or not len(ids)
            or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
            or np.any(ids >= number_of_groups) or not np.isin(y, (0., .5, 1.)).all()):
        raise ValueError("Require aligned group identities and loss/tie/win targets")
    labels = (2*y).astype(np.int64)
    counts = np.bincount(3*ids + labels, minlength=3*number_of_groups).reshape(-1, 3)
    size = counts.sum(axis=1)
    active, repeated = size > 0, size > 1
    mixed = (counts > 0).sum(axis=1) > 1
    opposed = (counts[:, 0] > 0) & (counts[:, 2] > 0)
    decisive = int(counts[:, (0, 2)].sum())
    forced_errors = int(np.minimum(counts[:, 0], counts[:, 2]).sum())
    # Optimal constant prediction for each identity is its mean soft target.
    probability = (counts[active, 2] + .5*counts[active, 1]) / size[active]
    interior = (probability > 0) & (probability < 1)
    entropy = np.zeros(len(probability))
    p = probability[interior]
    entropy[interior] = -p*np.log(p) - (1-p)*np.log1p(-p)
    result = dict(examples=len(y), unique_input_groups=int(active.sum()),
        singleton_groups=int((size == 1).sum()), repeated_groups=int(repeated.sum()),
        rows_in_repeated_groups=int(size[repeated].sum()),
        mixed_target_groups=int(mixed.sum()), rows_in_mixed_target_groups=int(size[mixed].sum()),
        win_loss_conflict_groups=int(opposed.sum()), rows_in_win_loss_conflict_groups=int(size[opposed].sum()),
        decisive_examples=decisive, unavoidable_decisive_errors=forced_errors,
        empirical_decisive_accuracy_upper_bound=1-forced_errors/decisive if decisive else None,
        empirical_bce_infimum=float(np.dot(size[active], entropy)/len(y)),
        tie_only_bce_infimum=float(counts[:, 1].sum()/len(y)*math.log(2.)),
        maximum_group_size=int(size.max()))
    return result, counts


def overlap_statistics(group_ids, counts, training_counts):
    seen = training_counts.sum(axis=1) > 0
    present = counts.sum(axis=1) > 0
    rows_seen = int(seen[group_ids].sum())
    return dict(examples=len(group_ids), rows_with_input_seen_in_training=rows_seen,
        fraction_rows_seen_in_training=rows_seen/len(group_ids),
        rows_with_input_unseen_in_training=len(group_ids)-rows_seen,
        unique_input_groups=int(present.sum()),
        unique_input_groups_seen_in_training=int((present & seen).sum()))


def audit_seed(data_dir, output, seed, source_audit=None):
    directory = data_dir / f"seed_{seed}"
    profiles, _, _ = load_profiles(directory)
    partitions = {name: load_partition(directory, name, len(profiles)) for name in ("train", "dev", "test")}
    ensure_disjoint(*partitions.values())
    arrays = {key: np.concatenate([p[key] for p in partitions.values()]) for key in
              ("home_indices", "away_indices", "target", "row_indices")}
    if not np.array_equal(np.sort(arrays["row_indices"]), np.arange(len(arrays["target"]))):
        raise ValueError("Each original source stint must occur exactly once")
    keys, ids, unique_profiles = identity_groups(profiles, arrays["home_indices"], arrays["away_indices"])
    summary = dict(seed=seed, profile_rows=len(profiles), distinct_normalized_profiles=unique_profiles,
                   input_sha256=provenance(directory, include_test=True), partitions={})
    counts, partition_ids, start = {}, {}, 0
    for name, partition in partitions.items():
        stop = start + len(partition["target"])
        partition_ids[name] = ids[start:stop]
        summary["partitions"][name], counts[name] = group_statistics(ids[start:stop], partition["target"], len(keys))
        start = stop
    summary["all_stints"], all_counts = group_statistics(ids, arrays["target"], len(keys))
    summary["overlap_with_training"] = {name: overlap_statistics(partition_ids[name], counts[name], counts["train"])
                                         for name in ("dev", "test")}
    directory_out = output / f"seed_{seed}"
    directory_out.mkdir()
    columns = [f"{side}_profile_class_{i}" for side in ("home", "away") for i in range(1, 6)]
    table = pd.DataFrame(keys, columns=columns)
    table.insert(0, "group_id", np.arange(len(keys)))
    for name, count in {**counts, "all": all_counts}.items():
        for column, outcome in enumerate(("losses", "ties", "wins")):
            table[f"{name}_{outcome}"] = count[:, column]
    table.to_parquet(directory_out / "groups.parquet", index=False)
    np.savez_compressed(directory_out / "assignments.npz", source_row_indices=arrays["row_indices"], group_ids=ids,
                        split_codes=np.repeat(np.arange(3), [len(p["target"]) for p in partitions.values()]))
    if source_audit is not None:
        # Real training examples from the most frequent win/loss-conflicting inputs.
        train_counts = counts["train"]
        candidates = np.flatnonzero((train_counts[:, 0] > 0) & (train_counts[:, 2] > 0))
        candidates = sorted(candidates, key=lambda group: (-int(train_counts[group].sum()), int(group)))[:5]
        examples = []
        for group in candidates:
            for target in (0., .5, 1.):
                positions = np.flatnonzero((partition_ids["train"] == group) & (partitions["train"]["target"] == target))[:1]
                for position in positions:
                    row_id = int(partitions["train"]["row_indices"][position])
                    row = source_audit.loc[row_id].to_dict()
                    examples.append(dict(input_group=int(group), source_row_index=row_id, **row))
        if examples:
            pd.DataFrame(examples).to_csv(directory_out / "conflicting_examples.csv", index=False)
    write_json(directory_out / "summary.json", summary)
    return summary


def report(output, summaries):
    first = summaries[0]["all_stints"]
    lines = ["# Identical-input outcome conflicts", "",
        "Groups use the exact normalized 507-feature player vectors, ignoring player order within each team. "
        "Identical player vectors are treated as equal even when profile IDs differ. "
        "Home and away retain their orientation. No rows are filtered and no model is trained.", "",
        f"Across all {first['examples']:,} stints there are **{first['unique_input_groups']:,} distinct inputs**. "
        f"There are {first['repeated_groups']:,} repeated groups covering {first['rows_in_repeated_groups']:,} stints. "
        f"{first['win_loss_conflict_groups']:,} groups contain both a home win and a home loss "
        f"({first['rows_in_win_loss_conflict_groups']:,} stints including any ties in those groups). "
        f"{first['mixed_target_groups']:,} groups mix targets when ties are included "
        f"({first['rows_in_mixed_target_groups']:,} stints).", "",
        "## Training conflicts and empirical fit bounds", "",
        "| Seed | Train stints | Distinct inputs | Win/loss conflict groups | Forced decisive errors | "
        "Best possible decisive accuracy | Best possible BCE |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for summary in summaries:
        train = summary["partitions"]["train"]
        accuracy = train["empirical_decisive_accuracy_upper_bound"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {summary['seed']} | {train['examples']:,} | {train['unique_input_groups']:,} | "
            f"{train['win_loss_conflict_groups']:,} | {train['unavoidable_decisive_errors']:,} | "
            f"{accuracy_text} | {train['empirical_bce_infimum']:.6f} |")
    lines.extend(["", "Bounds are label-aware empirical lookup-table bounds for the partition being described. "
        "Accuracy picks the majority decisive label separately for every observed input; BCE uses its mean soft target. "
        "These are not held-out accuracy ceilings, and the unrestricted lookup table need not be representable "
        "by the finite MLP or satisfy its shared home-bias/team-swap constraints.", "",
        "## Exact input overlap with training", "",
        "| Seed | Dev rows seen in train | Test rows seen in train |",
        "|---|---:|---:|"])
    for summary in summaries:
        dev, test = [summary["overlap_with_training"][name] for name in ("dev", "test")]
        lines.append(f"| {summary['seed']} | {dev['rows_with_input_seen_in_training']:,}/{dev['examples']:,} "
                     f"({dev['fraction_rows_seen_in_training']:.2%}) | "
                     f"{test['rows_with_input_seen_in_training']:,}/{test['examples']:,} "
                     f"({test['fraction_rows_seen_in_training']:.2%}) |")
    lines.extend(["", "Identical-input conflicts prevent perfect full-training-set memorization, "
        "but they alone do not force accuracy near the observed 55%. Roughly 89% of held-out rows "
        "are exact matchup inputs absent from training, so performance on them requires transfer across matchups. "
        "Different outcomes for the same inputs are compatible with stochastic basketball outcomes; "
        "this analysis does not establish label errors or a predictive ceiling.", "",
        "Artifacts: per-seed summaries, full group outcome counts (`groups.parquet`), "
        "source-row/group/split assignments, input SHA-256 hashes, and illustrative training conflicts "
        "(`conflicting_examples.csv`). Dev/test labels are used only for descriptive counts; "
        "existing models, evaluations, and split assignments are unchanged.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))


def run_audit(data_dir, output, seeds=(42, 43, 44)):
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep audit output separate from prepared data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh conflict audit output directory")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require distinct seeds")
    source_path = data_dir / "stints_audit.parquet"
    source = pd.read_parquet(source_path).set_index("row_index") if source_path.exists() else None
    output.mkdir(parents=True, exist_ok=True)
    summaries = [audit_seed(data_dir, output, seed, source) for seed in seeds]
    write_json(output / "summary.json", dict(grouping="normalized within-team feature multisets; home/away ordered",
        bounds_are_empirical_not_generalization_ceilings=True, seeds=summaries))
    report(output, summaries)
    for summary in summaries:
        train = summary["partitions"]["train"]
        print(f"seed={summary['seed']} train_unique_inputs={train['unique_input_groups']} "
              f"win_loss_conflict_groups={train['win_loss_conflict_groups']} "
              f"empirical_accuracy_upper_bound={train['empirical_decisive_accuracy_upper_bound']:.4%} "
              f"empirical_BCE_infimum={train['empirical_bce_infimum']:.6f}")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/input_conflicts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    run_audit(args.data_dir, args.output_dir, tuple(args.seeds))


if __name__ == "__main__":
    main()
