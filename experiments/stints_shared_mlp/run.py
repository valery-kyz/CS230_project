"""Run three objectives on both predeclared splits, then evaluate frozen tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.stints_attention_regression.data import validate_stint_policy
from . import train


DEFAULT_SHUFFLED_DATA = train.REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43"
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/loss_comparison_seed42"


def _partition_counts(summary, field="counts"):
    """Extract declared positive partition sizes without requiring tensor reads."""
    declarations = summary.get(field)
    if not isinstance(declarations, dict):
        raise ValueError(f"Prepared summary requires {field} for train, dev and test")
    counts = {}
    for name in ("train", "dev", "test"):
        declaration = declarations.get(name)
        value = declaration.get("examples") if isinstance(declaration, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Prepared {field} require positive integer partition sizes")
        counts[name] = value
    return counts


def _matched_cohort(directories):
    """Match cohort/filter policy while preserving existing partition membership.

    Filtering is applied independently within each predeclared partition.  A
    shuffled subset therefore need not retain the same train/dev/test counts
    as its chronological counterpart, even though the retained cohort size and
    inclusive duration cutoff must agree.  Unfiltered comparisons still require
    their original matching partition sizes.
    """
    summaries = {key: train.read_json(directory / "summary.json")
                 for key, directory in directories.items()}
    cutoffs = {key: validate_stint_policy(summary) for key, summary in summaries.items()}
    filtered = cutoffs["chronological"] is not None
    if filtered != (cutoffs["shuffled"] is not None):
        raise ValueError("Matched runs must use the same stint policy: both all or both duration_gte")
    if filtered and cutoffs["chronological"] != cutoffs["shuffled"]:
        raise ValueError("Matched filtered runs must use the same inclusive duration cutoff")
    for key, summary in summaries.items():
        expected = ("chronological" if key == "chronological" else
                    "random_stint_once_subset" if filtered else "random_stint_once")
        if summary.get("split_policy", "chronological") != expected:
            raise ValueError(f"{key}: prepared split policy must be {expected}")
    counts = {key: _partition_counts(summary) for key, summary in summaries.items()}
    if not filtered and counts["chronological"] != counts["shuffled"]:
        raise ValueError("Matched split policies must have the same partition sizes")
    retained = {}
    source = {}
    parents = {}
    for key, summary in summaries.items():
        count = sum(counts[key].values())
        retained[key] = summary.get("retained_stints", count)
        source[key] = summary.get("source_stints", count)
        if retained[key] != count:
            raise ValueError(f"{key}: partition sizes must cover the declared retained stint cohort")
        if (isinstance(source[key], bool) or not isinstance(source[key], int)
                or source[key] < count):
            raise ValueError(f"{key}: invalid source stint cohort size")
        if not filtered and source[key] != count:
            raise ValueError(f"{key}: all-stints partition sizes must cover the source cohort")
        if "parent_counts" in summary:
            parents[key] = _partition_counts(summary, "parent_counts")
            if (sum(parents[key].values()) != source[key]
                    or any(counts[key][name] > parents[key][name] for name in counts[key])):
                raise ValueError(f"{key}: retained partition sizes must fit the original parent counts")
    if retained["chronological"] != retained["shuffled"]:
        raise ValueError("Matched runs must have the same retained stint cohort size")
    if source["chronological"] != source["shuffled"]:
        raise ValueError("Matched runs must have the same source stint cohort size")
    if len(parents) == 2 and parents["chronological"] != parents["shuffled"]:
        raise ValueError("Matched runs must have the same original parent partition sizes")
    return dict(stint_policy="duration_gte" if filtered else "all",
                min_stint_seconds_inclusive=cutoffs["chronological"],
                filter_applies_to=["train", "dev", "test"] if filtered else [],
                source_stints=source["chronological"], retained_stints=retained["chronological"],
                counts=counts, parent_counts=parents)


def run(output_dir=DEFAULT_OUTPUT, chronological_data=train.DEFAULT_DATA,
        shuffled_data=DEFAULT_SHUFFLED_DATA, config=None, *, evaluate_test=True):
    output = Path(output_dir).resolve()
    config = train.validate_config(config or {})
    if config["shuffle_each_epoch"]:
        raise ValueError("Matched comparison preserves input order for both split policies")
    directories = {"chronological": Path(chronological_data).resolve(),
                   "shuffled": Path(shuffled_data).resolve()}
    cohort = _matched_cohort(directories)
    manifests = [train.read_json(directory / "feature_manifest.json") for directory in directories.values()]
    if manifests[0]["feature_names"] != manifests[1]["feature_names"]:
        raise ValueError("Matched runs must use identical feature definitions")
    output.mkdir(parents=True, exist_ok=True)
    matrix_path = output / "matrix.json"
    matrix = dict(config=config, datasets={key: str(value) for key, value in directories.items()},
                  losses=list(train.LOSSES), evaluate_test=evaluate_test,
                  cohort=cohort,
                  checkpoint_metric="val_joint_mse", test_after_all_checkpoints_frozen=True)
    if matrix_path.exists():
        previous = train.read_json(matrix_path)
        # Older all-stints matrices predate the cohort field.  Their other
        # fields must still match exactly; preserve the original file bytes
        # while allowing those completed experiments to resume unchanged.
        expected = matrix if "cohort" in previous else {
            key: value for key, value in matrix.items() if key != "cohort"}
        if previous != expected:
            raise ValueError("Existing run matrix differs; use a fresh output root")
    else:
        train.write_json(matrix_path, matrix)
    completed = []
    for policy, directory in directories.items():
        for loss_name in train.LOSSES:
            destination = output / policy / loss_name
            run_config = config | {"loss_name": loss_name}
            if (destination / "metrics.json").is_file():
                saved = train.read_json(destination / "config.json")
                if any(saved.get(key) != value for key, value in run_config.items()):
                    raise ValueError(f"Completed run has different configuration: {destination}")
                print(f"Keeping completed run {policy}/{loss_name}", flush=True)
            else:
                print(f"Training {policy}/{loss_name}", flush=True)
                train.run(directory, destination, run_config)
            completed.append(destination)
    # Final test reporting starts only once all six dev-selected checkpoints exist.
    if evaluate_test:
        for destination in completed:
            if not train.read_json(destination / "metrics.json").get("test_evaluated"):
                print(f"Final test: {destination.parent.name}/{destination.name}", flush=True)
                train.evaluate(destination, "test")
    from .report import run as report
    return report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chronological-data", type=Path, default=train.DEFAULT_DATA)
    parser.add_argument("--shuffled-data", type=Path, default=DEFAULT_SHUFFLED_DATA)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--no-test", action="store_true")
    for flag in ("epochs", "batch-size", "patience", "seed", "threads"):
        parser.add_argument(f"--{flag}", type=int)
    args = parser.parse_args()
    config = train.read_json(args.config) if args.config else {}
    for key in ("epochs", "batch_size", "patience", "seed", "threads"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    result = run(args.output_dir, args.chronological_data, args.shuffled_data, config,
                 evaluate_test=not args.no_test)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
