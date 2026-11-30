"""Train the original standalone pair and select both checkpoints on 2025–26."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE
from ..whole_game_attention_comparison import read_partition
from .chronological_data import DATA, read_development
from .standalone_export import export_ensemble
from .standalone_fit import fit_checkpoint


SEEDS = (42, 142)


def fit(seed):
    settings = {"training_seed": seed, "variant": "0", "epochs": 150, "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE, "data_manifest_sha256": sha256((DATA / "manifest.json").read_bytes()).hexdigest()}
    target = DATA.parent / f"seed_{seed}"
    with (DATA.parent / f".seed_{seed}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            existing = json.loads((target / "result.json").read_text())
            if any(existing.get(k) != value for k, value in settings.items()):
                raise ValueError(f"Existing run differs from the chronological protocol at {target}")
            return
        training = read_partition(DATA, "train", ATTENTION_INPUTS)
        validation = read_development(DATA)
        with TemporaryDirectory(dir=DATA.parent, prefix=f".fit-{seed}-") as temporary:
            work = Path(temporary) / "checkpoint"
            work.mkdir()
            fit_checkpoint("0", seed, training, validation, work, settings)
            work.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--seed", type=int, choices=SEEDS)
    action.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export_ensemble([DATA.parent / f"seed_{seed}/model.keras" for seed in SEEDS],
                        DATA.parent / "ensemble", (read_development(DATA),))
    else:
        fit(args.seed)
