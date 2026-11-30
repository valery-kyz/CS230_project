"""Fit one teammate projection variant against the ridge + co-play checkpoint for its split."""

import argparse
from fcntl import LOCK_EX, flock
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import tensorflow as tf

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE
from ..whole_game_attention_comparison import REFERENCE, read_partition
from .midseason_data import DATA
from .midseason_fit import fit_hybrid
from .teammate_projection_model import TANH_MLP_VARIANTS, build_projection_hybrid


OUTPUT = Path(__file__).resolve().parent / "artifacts/teammate_projections"
SPLITS = ("chronological_42", "shuffled_42", "shuffled_43", "shuffled_44")
VARIANTS = ("key_mlp", "key_value_mlp", "qk_tanh")


def fit(split, variant):
    protocol, seed_text = split.split("_")
    seed = int(seed_text)
    threads = 3 if split == "shuffled_44" else 4
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if protocol == "chronological":
        data, baseline = DATA, DATA.parent / "hybrid_42"
    else:
        archive = REFERENCE / f"seed_{seed}"
        data, baseline = archive / "data", archive / "run/ridge_coplay_attention"
    settings = {
        "model": variant, "split": split, "training_seed": seed, "epochs": 150,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "intra_op_threads": threads,
        "data_manifest_sha256": sha256((data / "manifest.json").read_bytes()).hexdigest(),
    }
    directory = OUTPUT / split
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / variant
    with (directory / f".{variant}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            saved = json.loads((target / "result.json").read_text())
            if any(saved.get(k) != v for k, v in settings.items()) or not (target / "model.keras").is_file():
                raise ValueError(f"Existing checkpoint differs from the requested fit at {target}")
            return
        training, validation = [read_partition(data, part, ATTENTION_INPUTS) for part in ("train", "validation")]
        with TemporaryDirectory(prefix=f".fit-{variant}-", dir=directory) as temporary:
            work = Path(temporary) / "checkpoint"
            work.mkdir()
            fit_hybrid(training, validation, work, settings, build_model=partial(build_projection_hybrid, variant))
            reference, current = [pd.read_parquet(path / "predictions-validation.parquet")
                                  .set_index("game_id", verify_integrity=True)
                                  for path in (baseline, work)]
            pd.testing.assert_index_equal(reference.index, current.index)
            np.testing.assert_array_equal(reference.home_win, current.home_win)
            np.testing.assert_allclose(reference.base_logit, current.base_logit, rtol=0, atol=1e-9)
            work.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--variant", required=True, choices=(*VARIANTS, *TANH_MLP_VARIANTS))
    args = parser.parse_args()
    fit(args.split, args.variant)
