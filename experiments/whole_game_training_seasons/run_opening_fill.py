"""Fit both TA training windows with opening profiles and a phase-final fallback."""

import argparse
from pathlib import Path

from model.common import file_hash, write_json
from .prepare_opening_fill import OUTPUT
from .run_nine import MODELS, PROTECTED, SHARED, archived_fits, compare, fit_freeze_evaluate, reference, verify_reference


def run(root=OUTPUT, workers=3):
    verify_reference()
    root = Path(root).resolve()
    data, output = root / "data", root / "runs"
    summary = SHARED.read(data / "summary.json")
    hashes, jobs = {}, []
    for seed in reference.SEEDS:
        name = f"seed_{seed}"
        original = reference.DATA / "all_six" / name
        six, nine = (data / arm / name for arm in ("six", "nine"))
        for file in PROTECTED:
            if file_hash(six / file) != file_hash(nine / file):
                raise ValueError(f"Held-out data or transform differs across arms for {name}: {file}")
        for split in ("dev", "test"):
            for suffix in ("_audit.parquet", "_source_indices.npy"):
                file = f"{split}{suffix}"
                if file_hash(six / file) != file_hash(original / file):
                    raise ValueError(f"Held-out game assignments differ from TA report for {name}: {file}")
            path = archived_fits(seed)["cross_coplay"] / f"{split}_predictions.npz"
            hashes[str(path)] = file_hash(path)
        for arm, folder in (("six", six), ("nine", nine)):
            hashes.update({str(path): file_hash(path) for path in folder.iterdir()})
            jobs.append((folder, output / arm / name, seed, f"all_{arm}"))

    output.mkdir(parents=True, exist_ok=True)
    manifest_file = output / "experiment_manifest.json"
    plan = {"settings": SHARED.SETTINGS, "counts": summary["counts"], "verified_sha256": hashes}
    if manifest_file.exists() and SHARED.read(manifest_file) != plan:
        raise ValueError("Prepared data or archived evaluation inputs changed")
    write_json(manifest_file, plan)
    fit_freeze_evaluate(jobs, output, workers)
    if any(file_hash(Path(path)) != digest for path, digest in hashes.items()):
        raise ValueError("Prepared or archived inputs changed during the experiment")
    result = compare(data, output / "nine", summary, six_output=output / "six")
    result["profile_coverage"] = summary["profile_coverage"]
    result["preprocessing"] = summary["preprocessing"]
    write_json(root / "comparison.json", result)
    for model, metrics in result["models"].items():
        print(f"{MODELS[model]}: {metrics['six']['accuracy']:.2%} to {metrics['nine']['accuracy']:.2%}; "
              f"log loss {metrics['six']['log_loss']:.4f} to {metrics['nine']['log_loss']:.4f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
