"""Stream prepared tensors and compare every player slot to rebuilt profiles.

This is an integrity audit, including the held-out partition's inputs only.
It never evaluates a model and does not alter datasets or training jobs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def _array_header(stream):
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError(f"Unsupported NPY header version: {version}")
    shape, fortran_order, dtype = readers[version](stream)
    if fortran_order or dtype != np.dtype("float32"):
        raise ValueError("Require row-major float32 player tensors")
    return shape, dtype


def audit(data_dir, vectors_path, output_dir, batch_rows=512):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    manifest = json.loads((data_dir / "feature_manifest.json").read_text())
    with np.load(vectors_path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        names = archive["feature_names"].tolist()
        profile_keys = pd.MultiIndex.from_arrays(
            [archive["season"], archive["season_type"], archive["player_id"]])
    if names != manifest["feature_names"] or not profile_keys.is_unique:
        raise ValueError("Rebuilt profile keys or feature order are inconsistent")
    if vectors.shape != (len(profile_keys), len(names)) or not np.isfinite(vectors).all():
        raise ValueError("Invalid rebuilt player vectors")
    feature_count = len(names)
    comparisons, statistics = [], []
    for split in ("train", "dev", "test"):
        columns = [f"{side}_player_{i}_id" for side in ("home", "away") for i in range(1, 6)]
        frame = pd.read_parquet(data_dir / f"{split}_audit.parquet",
                                columns=["season", "season_type", "array_index", *columns])
        if not np.array_equal(frame.array_index, np.arange(len(frame))):
            raise ValueError(f"{split}: audit and tensor rows are misaligned")
        with zipfile.ZipFile(data_dir / f"{split}.npz") as archive:
            for side in ("home", "away"):
                ids = frame[[f"{side}_player_{i}_id" for i in range(1, 6)]].to_numpy(np.int64)
                keys = pd.MultiIndex.from_arrays([
                    np.repeat(frame.season.to_numpy(), 5),
                    np.repeat(frame.season_type.to_numpy(), 5), ids.reshape(-1)])
                positions = profile_keys.get_indexer(keys).reshape(-1, 5)
                if np.any(positions < 0):
                    raise ValueError(f"{split}/{side}: player profile key was not rebuilt")
                total = np.zeros(feature_count, np.float64)
                squares = np.zeros(feature_count, np.float64)
                minimum = np.full(feature_count, np.inf)
                maximum = np.full(feature_count, -np.inf)
                nonfinite = mismatches = different = zeros = 0
                max_difference = 0.0
                with archive.open(f"{side}.npy") as stream:
                    shape, dtype = _array_header(stream)
                    if shape != (len(frame), 5, feature_count):
                        raise ValueError(f"{split}/{side}: unexpected tensor shape {shape}")
                    for start in range(0, len(frame), batch_rows):
                        count = min(batch_rows, len(frame) - start)
                        elements = count * 5 * feature_count
                        payload = stream.read(elements * dtype.itemsize)
                        if len(payload) != elements * dtype.itemsize:
                            raise ValueError(f"{split}/{side}: truncated tensor")
                        actual = np.frombuffer(payload, dtype=dtype).reshape(count, 5, feature_count)
                        expected = vectors[positions[start:start + count]]
                        nonfinite += int((~np.isfinite(actual)).sum())
                        difference = np.abs(actual - expected)
                        different += int(np.count_nonzero(actual != expected))
                        mismatches += int(np.count_nonzero(difference > (1e-6 + 1e-6 * np.abs(expected))))
                        max_difference = max(max_difference, float(np.max(difference)))
                        zeros += int(np.all(actual == 0, axis=-1).sum())
                        double = actual.astype(np.float64)
                        total += double.sum(axis=(0, 1))
                        squares += np.square(double).sum(axis=(0, 1))
                        minimum = np.minimum(minimum, actual.min(axis=(0, 1)))
                        maximum = np.maximum(maximum, actual.max(axis=(0, 1)))
                    if stream.read(1):
                        raise ValueError(f"{split}/{side}: unexpected trailing array data")
                appearances = len(frame) * 5
                means = total / appearances
                deviations = np.sqrt(np.maximum(0, squares / appearances - means ** 2))
                comparison = dict(split=split, side=side, stints=len(frame),
                                  player_vectors=appearances, feature_values=appearances * feature_count,
                                  nonfinite_values=nonfinite, differing_float_values=different,
                                  mismatched_values_at_tolerance=mismatches,
                                  max_absolute_reconstruction_error=max_difference,
                                  all_zero_player_vectors=zeros)
                comparisons.append(comparison)
                print(json.dumps(comparison), flush=True)
                for i, name in enumerate(names):
                    statistics.append(dict(split=split, side=side, feature=name,
                                           appearance_weighted_mean=means[i],
                                           appearance_weighted_std=deviations[i],
                                           minimum=minimum[i], maximum=maximum[i]))
    result = dict(status="passed" if all(row["nonfinite_values"] == 0
                                         and row["mismatched_values_at_tolerance"] == 0
                                         for row in comparisons) else "failed",
                  feature_count=feature_count, model_performance_evaluated=False,
                  held_out_inputs_checked_for_integrity_only=True, tensors=comparisons,
                  notes=["Means/stds here weight repeated lineup appearances; preprocessing fits unique training profiles.",
                         "This verifies reconstruction, not the semantic correctness of source cleaning rules."])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tensor_reconstruction.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output_dir / "tensor_feature_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data_dir, args.vectors, args.output_dir)
    if result["status"] != "passed":
        raise SystemExit("Player tensor reconstruction failed; inspect tensor_reconstruction.json")


if __name__ == "__main__":
    main()
