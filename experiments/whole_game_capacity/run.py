"""Train matched capacity variants on randomly shuffled whole-game partitions."""

import argparse
from dataclasses import asdict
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
from .model import VARIANTS, build_hybrid


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
EPOCHS = 150


def fit_seed(data_root, output, seed, variants):
    source = data_root / f"seed_{seed}"
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest["split_strategy"] != "shuffled" or manifest["split_settings"]["seed"] != seed
            or manifest.get("profile_timing", "opening") != "opening"
            or manifest.get("training_seasons") is not None or manifest["acquisition_gaps"]):
        raise ValueError(f"Expected a full-cohort shuffled opening-profile partition at {source}")
    partitions = [read_partition(source, split, coplay.ATTENTION_INPUTS) for split in ("train", "validation")]
    training, validation = partitions
    game_ids = np.concatenate([part["game_id"] for part in partitions])
    if len(np.unique(game_ids)) != len(game_ids):
        raise ValueError("Game IDs repeat within or between training and validation")
    protocol = {
        "seed": seed, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "data_manifest_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "game_order_sha256": sha256("\n".join(map(str, game_ids)).encode()).hexdigest(),
        "games": {key: part["count"] for key, part in manifest["partitions"].items()},
    }
    train_inputs, val_inputs = [{key: part[key] for key in coplay.ATTENTION_INPUTS} for part in partitions]
    train_wins, val_wins = [part["home_win"].astype("float32")[:, None] for part in partitions]
    width = manifest["roster_width"]

    # The hybrid learns on ridge predictions made out of fold. Validation and
    # exported models use a ridge refit on the entire training partition.
    design = ridge.roster_difference(training)
    margins = training["margin"]
    oof, _ = ridge.crossfit_ridge(design, margins, seed)
    scale = ridge.fit_probability_scale(oof, train_wins[:, 0])
    coefficients, intercept = ridge.fit_ridge(design, margins)
    frozen = ridge.build_ridge(width, coefficients, intercept, scale)
    train_inputs["ridge_offset"] = (scale * oof)[:, None]
    val_inputs["ridge_offset"] = score(frozen, validation, ridge.CORE_INPUTS)["logit"][:, None]

    for variant in variants:
        parent = output / f"variant_{variant}"
        parent.mkdir(parents=True, exist_ok=True)
        directory = parent / f"seed_{seed}"
        config = {**protocol, "variant": variant, "architecture": asdict(VARIANTS[variant])}
        config = json.loads(json.dumps(config))  # Use the same list representation as saved JSON.
        with (parent / f".seed_{seed}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if directory.exists():
                result = json.loads((directory / "result.json").read_text())
                if any(result.get(key) != value for key, value in config.items()):
                    raise ValueError(f"Existing result has a different configuration at {directory}")
                print(f"Already fitted variant {variant}, seed {seed}", flush=True)
                continue
            with TemporaryDirectory(prefix=f".fit-{seed}-", dir=parent) as temporary:
                work = Path(temporary) / "checkpoint"
                work.mkdir()
                keras.backend.clear_session()
                keras.utils.set_random_seed(seed)
                fit, export = build_hybrid(variant, width, frozen)
                print(f"Fitting variant {variant}, seed {seed}: {VARIANTS[variant].description}", flush=True)
                epoch = _fit_attention(
                    fit, train_inputs, val_inputs, train_wins, val_wins, work, EPOCHS,
                    debug=False, profile_batch=None, include_initial=True,
                    learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                )
                export.save(work / "model.keras")
                saved = keras.saving.load_model(work / "model.keras", compile=False, safe_mode=True)
                measured = evaluate(saved, validation, work / "predictions-validation.parquet", coplay.ATTENTION_INPUTS)
                history = json.loads((work / "history.json").read_text())
                losses = [history["initial_validation_loss"], *history["val_loss"]]
                np.testing.assert_allclose(measured["win_log_loss"], losses[epoch], atol=2e-6, rtol=0)
                result = {
                    **config, "selected_epoch": epoch, "trainable_parameters": fit.count_params(),
                    "validation_log_loss": measured["win_log_loss"], "validation_accuracy": measured["winner_accuracy"],
                }
                _write_json(work / "result.json", result)
                work.rename(directory)
                print(f"Finished variant {variant}, seed {seed}: {measured}", flush=True)
                del fit, export, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--data-root", type=Path, default=ARTIFACTS / "data")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    for seed in dict.fromkeys(args.seeds):
        fit_seed(args.data_root.resolve(), args.output_dir.resolve(), seed, list(dict.fromkeys(args.variants)))


if __name__ == "__main__":
    main()
