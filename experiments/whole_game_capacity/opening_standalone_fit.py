"""Train each member of the standard standalone ensemble on a matched opening fold."""

import argparse
import json
from hashlib import sha256

from .midseason_fit import fit_prepared
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_final_data import ROOT as FINAL_ROOT
from .opening_original_ensemble_report import RUNS
from .standalone_fit import fit_checkpoint


SEEDS = tuple(RUNS)
ROOT = ASOF_ROOT.with_name("opening_standalone")
PROFILES = {"asof": (ASOF_ROOT, "asof-missing"), "final": (FINAL_ROOT, "closing")}


def train(season, profiles, seed, *, data_root=None, run_root=ROOT):
    if profiles == "final" and season == FOLDS[-1]:
        raise ValueError("The current season's final profile fold is unavailable")
    profile_root, timing = PROFILES[profiles]
    if data_root is None:
        data_root = profile_root
    data = data_root / season / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["profile_timing"] != timing or manifest["split_strategy"] != "chronological":
        raise ValueError(f"Unexpected profile timing or split at {data}")
    target = run_root / profiles / season / f"seed_{seed}"
    target.parent.mkdir(parents=True, exist_ok=True)
    protocol = {
        "architecture": "standard standalone co-play",
        "training_rows": "entire outer training partition",
        "train_game_ids_sha256": manifest["partitions"]["train"]["ordered_ids_sha256"],
    }

    def fit(training, validation, work, config):
        for name, partition in (("train", training), ("validation", validation)):
            actual = sha256("\n".join(partition["game_id"]).encode()).hexdigest()
            if actual != manifest["partitions"][name]["ordered_ids_sha256"]:
                raise ValueError(f"Unexpected {name} games at {data}")
        fit_checkpoint("0", seed, training, validation, work, config)

    fit_prepared(data, target, seed, fit, protocol=protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=FOLDS, required=True)
    parser.add_argument("--profiles", choices=PROFILES, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    args = parser.parse_args()
    train(args.season, args.profiles, args.seed)
