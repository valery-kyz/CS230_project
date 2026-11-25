"""Train attention on the frozen 452-feature, regular-season-profile dataset."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .feature_set import load_feature_set

EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
DEFAULT_DATA_DIR = REPO / "project/data/processed/stints_6seasons_regular_profiles_452_min120"
SHARED_CONFIG = REPO / "experiments/stints_attention_regression/config.json"


def _read(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing {path}. Prepare this experiment's regular-season-profile dataset first.")
    return json.loads(path.read_text())


def validate_dataset(directory):
    """Require the exact frozen columns and profile policy before loading tensors."""
    directory = Path(directory)
    spec = load_feature_set()
    dataset_spec_path = directory / "feature_set.json"
    if not dataset_spec_path.is_file():
        raise ValueError(f"Missing {dataset_spec_path}. Prepare this experiment's dataset first.")
    dataset_spec = load_feature_set(dataset_spec_path)
    if dataset_spec["feature_set_id"] != spec["feature_set_id"]:
        raise ValueError("Dataset feature_set_id differs from this experiment's frozen feature_set.json")
    manifest = _read(directory / "feature_manifest.json")
    summary = _read(directory / "summary.json")
    build_report = _read(directory / "build_report.json")
    if build_report.get("status") != "complete":
        raise ValueError("Require a complete regular-season-profile build_report.json before training")
    expected = dict(
        profile_source_policy=spec["profile_source_policy"], profile_season_type="Regular Season",
        missing_profile_policy=spec["missing_profile_policy"], feature_set_id=spec["feature_set_id"],
        original_feature_count=spec["original_feature_count"], feature_count=spec["feature_count"],
        excluded_feature_count=spec["excluded_feature_count"],
        excluded_feature_names=spec["excluded_feature_names"],
    )
    for label, artifact in (("feature manifest", manifest), ("summary", summary), ("build report", build_report)):
        for key, value in expected.items():
            if artifact.get(key) != value:
                raise ValueError(f"Dataset {label} has incompatible {key}; require the frozen regular-season-profile policy")
    if manifest.get("feature_names") != spec["feature_names"]:
        raise ValueError("Dataset feature order differs from the frozen retained feature names")
    if _read(directory / "preprocessing.json").get("feature_names") != spec["feature_names"]:
        raise ValueError("Dataset preprocessing uses a different feature order")
    source_count = summary.get("source_stints")
    from experiments.stints_attention_regression.data import validate_stint_policy
    cutoff = validate_stint_policy(summary)
    if isinstance(source_count, bool) or not isinstance(source_count, int) or source_count < 1:
        raise ValueError("Require a positive source stint count")
    if (build_report.get("source_stints") != source_count
            or build_report.get("retained_stints") != summary.get("retained_stints")
            or build_report.get("excluded_stints") != summary.get("excluded_stints")
            or build_report.get("actual_game_phases_preserved") is not True):
        raise ValueError("Build report must match cohort counts and preserve original game phases")
    if cutoff is None:
        if build_report.get("playoff_stints_retained") is not True:
            raise ValueError("Build report must confirm every source playoff stint was preserved")
    elif (build_report.get("min_stint_seconds_inclusive") != cutoff
          or build_report.get("filter_applies_to") != ["train", "dev", "test"]
          or build_report.get("rows_filtered_by_duration_only") is not True):
        raise ValueError("Build report must confirm the inclusive duration cutoff for all splits")
    _validate_profile_audits(directory, summary)
    return manifest


def _validate_profile_audits(directory, summary):
    """Check train/dev provenance without reading labels or held-out assignments."""
    import pandas as pd

    flags = [f"{side}_player_{slot}_has_regular_season_profile"
             for side in ("home", "away") for slot in range(1, 6)]
    for split in ("train", "dev"):
        try:
            audit = pd.read_parquet(directory / f"{split}_audit.parquet",
                                    columns=["profile_season_type", *flags])
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"{split}: require regular-season profile provenance and ten availability flags") from error
        if (len(audit) != summary.get("counts", {}).get(split, {}).get("examples")
                or not audit.profile_season_type.eq("Regular Season").all()):
            raise ValueError(f"{split}: profile_season_type or profile-audit row count disagrees with the dataset")
        if any(not pd.api.types.is_bool_dtype(audit[column]) or audit[column].isna().any() for column in flags):
            raise ValueError(f"{split}: profile availability flags must be complete booleans")


def build_config(directory, overrides=None):
    """Reuse shared defaults with manifest-sized inputs, context, and fixed order."""
    manifest = validate_dataset(directory)
    defaults = _read(SHARED_CONFIG)
    defaults["model_config"]["feature_count"] = manifest["feature_count"]
    defaults["model_config"]["use_context"] = True
    defaults["shuffle_each_epoch"] = False
    values = copy.deepcopy(overrides or {})
    model = defaults["model_config"] | values.get("model_config", {})
    if model["feature_count"] != manifest["feature_count"]:
        raise ValueError(f"model_config.feature_count must match the frozen {manifest['feature_count']}-feature manifest")
    if not isinstance(model.get("use_context"), bool):
        raise ValueError("model_config.use_context must be a boolean")
    config = defaults | values
    config["model_config"] = model
    config["loss_config"] = defaults["loss_config"] | values.get("loss_config", {})
    if config["shuffle_each_epoch"] is not False:
        raise ValueError("This experiment preserves the saved one-time shuffle; shuffle_each_epoch must be false")
    return config


def run(directory, output, config=None):
    """Validate this experiment's data policy and delegate to the shared trainer."""
    configured = build_config(directory, config)
    from experiments.stints_attention_regression.train import run as train_attention
    return train_attention(directory, output, configured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional shared-trainer JSON overrides")
    for key in ("epochs", "batch_size", "patience", "seed", "threads"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--short-stint-weight", type=float)
    parser.add_argument("--garbage-time-weight", type=float)
    parser.add_argument("--home-advantage-init", type=float)
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--use-context", dest="use_context", action="store_true")
    context.add_argument("--no-context", dest="use_context", action="store_false",
                         help="Use the players-only attention variant")
    parser.set_defaults(use_context=None)
    args = parser.parse_args()
    config = _read(args.config) if args.config else {}
    for key in ("epochs", "batch_size", "patience", "seed", "threads", "learning_rate"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ("short_stint_weight", "garbage_time_weight"):
        if getattr(args, key) is not None:
            config.setdefault("loss_config", {})[key] = getattr(args, key)
    if args.home_advantage_init is not None:
        config.setdefault("model_config", {})["home_advantage_init"] = args.home_advantage_init
    if args.use_context is not None:
        config.setdefault("model_config", {})["use_context"] = args.use_context
    try:
        run(args.data_dir, args.output_dir, config)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
