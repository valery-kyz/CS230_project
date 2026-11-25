"""Four matched target/split runs; tests evaluated after all checkpoints freeze."""
import argparse
from pathlib import Path

from experiments.stints_shared_mlp.run import _matched_cohort
from . import train


DEFAULT_SHUFFLED = train.REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43_min60"
DEFAULT_OUTPUT = train.EXPERIMENT / "outputs/label_comparison_min60_seed42"


def run(output_dir=DEFAULT_OUTPUT, chronological_data=train.DEFAULT_DATA,
        shuffled_data=DEFAULT_SHUFFLED, config=None, *, evaluate_test=True, analyze=True):
    config = train.validate_config(config)
    output = Path(output_dir).resolve()
    directories = dict(chronological=Path(chronological_data).resolve(), shuffled=Path(shuffled_data).resolve())
    cohort = _matched_cohort(directories)
    if cohort["min_stint_seconds_inclusive"] != 60:
        raise ValueError("Use the existing inclusive 60-second filtered cohort")
    names = [train.read_json(directory / "feature_manifest.json")["feature_names"] for directory in directories.values()]
    if names[0] != names[1]:
        raise ValueError("Feature definitions differ")
    output.mkdir(parents=True, exist_ok=True)
    matrix = dict(config=config, datasets={name: str(path) for name, path in directories.items()},
        cohort=cohort, labels=list(train.LABELS), evaluate_test=evaluate_test,
        checkpoint_metric="val_outcome_bce", test_after_all_checkpoints_frozen=True)
    path = output / "matrix.json"
    if path.exists():
        if train.read_json(path) != matrix:
            raise ValueError("Existing matrix configuration differs")
    else:
        train.write_json(path, matrix)
    completed = []
    for policy, directory in directories.items():
        for kind in train.LABELS:
            destination = output / policy / kind
            selected = config | dict(label_kind=kind)
            if (destination / "metrics.json").is_file():
                saved = train.read_json(destination / "config.json")
                if any(saved.get(key) != value for key, value in selected.items()):
                    raise ValueError("Completed run configuration differs")
                print(f"Keeping completed {policy}/{kind}", flush=True)
            else:
                print(f"Training {policy}/{kind}", flush=True)
                train.run(directory, destination, selected)
            completed.append(destination)
    if evaluate_test:
        for destination in completed:
            if not train.read_json(destination / "metrics.json").get("test_evaluated"):
                print(f"Final test: {destination.parent.name}/{destination.name}", flush=True)
                train.evaluate(destination, "test")
    from .report import run as report
    result = report(output)
    if analyze:
        from .analyze_embeddings import run as analyze_embeddings
        result["embedding_analysis"] = analyze_embeddings(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chronological-data", type=Path, default=train.DEFAULT_DATA)
    parser.add_argument("--shuffled-data", type=Path, default=DEFAULT_SHUFFLED)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    args = parser.parse_args()
    result = run(args.output_dir, args.chronological_data, args.shuffled_data,
                 dict(epochs=args.epochs), evaluate_test=not args.no_test, analyze=not args.no_analysis)
    print({key: value for key, value in result.items() if key != "embedding_analysis"}, flush=True)


if __name__ == "__main__":
    main()
