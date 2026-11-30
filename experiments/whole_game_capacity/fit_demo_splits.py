"""Refit a hybrid model and its ridge on one new split of the project demo."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from nba_lineup_demo.models import coplay, ridge
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE, _fit_attention, _write_json

from ..whole_game_attention_comparison import evaluate, read_partition, score
from .model import build_hybrid
from .run import ARTIFACTS, EPOCHS


VARIANTS = ("0", "2", "7", "6", "3", "2+7")


def split_protocol(source, seed):
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["split_strategy"] != "shuffled" or manifest["split_settings"]["seed"] != seed
            or manifest["training_seasons"] != 9 or manifest["profile_timing"] != "opening-fill"
            or manifest["acquisition_gaps"]):
        raise ValueError(f"Expected the nine-season opening-fill demo assignment for seed {seed} at {source}")
    ids = []
    counts = {}
    for split in ("train", "validation", "test"):
        with np.load(source / f"{split}.npz", allow_pickle=False) as arrays:
            game_ids = arrays["game_id"]
        counts[split] = len(game_ids)
        if len(game_ids) != manifest["partitions"][split]["count"]:
            raise ValueError(f"Game count differs from the manifest for {split}")
        ids.extend(map(str, game_ids))
    if len(set(ids)) != len(ids):
        raise ValueError("Game IDs must be unique within and across all partitions")
    config = {"seed": seed, "games": counts, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
              "learning_rate": LEARNING_RATE, "data_manifest_sha256": sha256(manifest_bytes).hexdigest(),
              "game_order_sha256": sha256("\n".join(ids).encode()).hexdigest()}
    return config, manifest["roster_width"]


def fresh_ridge(training, seed, width):
    design = ridge.roster_difference(training)
    margins = training["margin"]
    oof, _ = ridge.crossfit_ridge(design, margins, seed)
    scale = ridge.fit_probability_scale(oof, training["home_win"])
    coefficients, intercept = ridge.fit_ridge(design, margins)
    return ridge.build_ridge(width, coefficients, intercept, scale), (scale * oof)[:, None]


def fit_and_score(source, work, width, config):
    names = coplay.ATTENTION_INPUTS
    training, validation = [read_partition(source, split, names) for split in ("train", "validation")]
    seed, variant = config["seed"], config["variant"]
    frozen, training_offsets = fresh_ridge(training, seed, width)
    train_inputs, val_inputs = [{key: part[key] for key in names} for part in (training, validation)]
    train_inputs["ridge_offset"] = training_offsets
    val_inputs["ridge_offset"] = score(frozen, validation, ridge.CORE_INPUTS)["logit"][:, None]
    keras.utils.set_random_seed(seed)
    fit, export = build_hybrid(variant, width, frozen)
    print(f"Training variant {variant} on demo split {seed}", flush=True)
    epoch = _fit_attention(
        fit, train_inputs, val_inputs, training["home_win"].astype(np.float32)[:, None],
        validation["home_win"].astype(np.float32)[:, None], work, EPOCHS, debug=False,
        profile_batch=None, include_initial=True, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
    )
    export.save(work / "model.keras")
    saved = keras.saving.load_model(work / "model.keras", compile=False, safe_mode=True)
    result = {**config, "selected_epoch": epoch, "trainable_parameters": fit.count_params()}
    result["validation"] = evaluate(saved, validation, work / "predictions-validation.parquet", names)
    history = json.loads((work / "history.json").read_text())
    losses = [history["initial_validation_loss"], *history["val_loss"]]
    np.testing.assert_allclose(result["validation"]["win_log_loss"], losses[epoch], atol=2e-6, rtol=0)
    test = read_partition(source, "test", names)
    result["test"] = evaluate(saved, test, work / "predictions-test.parquet", names)
    _write_json(work / "result.json", result)


def train_variant(root, seed, variant):
    folder = root / f"seed_{seed}"
    source = folder / "data"
    config, width = split_protocol(source, seed)
    config["variant"] = variant
    model_id = "variant_" + variant.replace("+", "_")
    directory = folder / model_id
    with (folder / f".{model_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if directory.exists():
            existing = json.loads((directory / "result.json").read_text())
            if any(existing.get(k) != v for k, v in config.items()):
                raise ValueError(f"Existing results at {directory} use different data or fit settings")
            print(f"Reusing {directory}", flush=True)
            return
        with TemporaryDirectory(prefix=f".fit-{variant}-", dir=folder) as temporary:
            work = Path(temporary) / "run"
            work.mkdir()
            fit_and_score(source, work, width, config)
            work.rename(directory)
        print(f"Saved {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS / "new_demo_splits")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train_variant(args.root.resolve(), args.seed, args.variant)


if __name__ == "__main__":
    main()
