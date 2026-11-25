"""Evaluate point predictions on an explicitly selected train/dev/test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from .data import RANDOM_SPLIT_POLICIES, check_audit_split_separation, load_split
from .train import digest, predict_points, read_json, regression_metrics, write_json


def run(checkpoint, directory, split="dev", batch_size=256):
    checkpoint = Path(checkpoint).resolve()
    directory = Path(directory).resolve()
    record = read_json(checkpoint.parent / "config.json")
    if record.get("objective") != "point_difference":
        raise ValueError("Checkpoint must be a stint point-difference regressor")
    saved_manifest = read_json(checkpoint.parent / "feature_manifest.json")
    source_manifest = read_json(directory / "feature_manifest.json")
    if (saved_manifest["feature_names"] != source_manifest["feature_names"]
            or read_json(checkpoint.parent / "preprocessing.json") != read_json(directory / "preprocessing.json")):
        raise ValueError("Evaluation feature order/preprocessing differs from training")
    feature_count = record["model_config"]["feature_count"]
    # Audit separation against earlier partitions without loading their tensors.
    context_args = {"use_context": True} if record["model_config"].get("use_context", False) else {}
    data = load_split(directory, split, feature_count, **context_args)
    if record.get("split_policy", "chronological") != data.split_policy:
        raise ValueError("Checkpoint and evaluation split policies differ")
    if data.split_policy in RANDOM_SPLIT_POLICIES and record.get("split_manifest_id") != data.split_manifest_id:
        raise ValueError("Checkpoint and evaluation shuffle manifests differ")
    for name, expected in record["input_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Prepared training/dev data changed: {name}")
    # Training already checked train/dev; an explicit test evaluation checks
    # every partition's policy/identity separation using only small audits.
    if split == "test":
        check_audit_split_separation(directory)
    network = keras.models.load_model(checkpoint, compile=False)
    predictions = predict_points(network, data, batch_size)
    result = dict(split=split, split_policy=data.split_policy, split_manifest_id=data.split_manifest_id,
                  objective="point_difference", checkpoint=str(checkpoint),
                  data_sha256=digest(directory / f"{split}.npz"),
                  metrics=regression_metrics(predictions, data, record["loss_config"]),
                  constant_baseline=regression_metrics(np.full(len(data), record["train_mean"]),
                                                       data, record["loss_config"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise ValueError("Use a new evaluation output file")
    record = read_json(args.checkpoint.parent / "config.json")
    result = run(args.checkpoint, args.data_dir or record["data_dir"], args.split, args.batch_size)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
