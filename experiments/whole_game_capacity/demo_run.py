"""Fit shortlisted capacity variants on the three archived project-demo splits."""

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS

from ..whole_game_attention_comparison import REFERENCE, run_seed
from .model import COMBINATIONS, build_hybrid


MODEL_ID = "nonlinear_player_encoder"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SHORTLIST = ("4", "3", "2", "8b", "7", "6")


def build_candidate(variant, width, _home_bias, frozen_ridge):
    return build_hybrid(variant, width, frozen_ridge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=(42, 43, 44), nargs="+", default=[42, 43, 44])
    parser.add_argument("--variants", choices=(*SHORTLIST, *COMBINATIONS), nargs="+", default=["4"])
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--runs", type=Path, help="Override the default artifact root for the requested models")
    args = parser.parse_args()
    reference = args.reference.resolve()
    for variant in dict.fromkeys(args.variants):
        if variant == "4":
            # The previously published nonlinear encoder has its own artifact root.
            model_id = MODEL_ID
            runs = (args.runs or ARTIFACTS / "demo_matched").resolve()
        else:
            model_id = "variant_" + variant.replace("+", "_")
            group = "demo_combinations" if variant in COMBINATIONS else "demo_candidates"
            runs = (args.runs or ARTIFACTS / group).resolve() / model_id
        if runs.is_relative_to(reference):
            parser.error("Choose a run directory outside the reference archive")
        runs.mkdir(exist_ok=True, parents=True)
        for seed in dict.fromkeys(args.seeds):
            directory = runs / f"seed_{seed}"
            if directory.exists():
                saved = json.loads((directory / "comparison.json").read_text())
                if (saved["seed"] != seed or Path(saved["reference"]) != reference / f"seed_{seed}"
                        or model_id not in saved["models"]):
                    raise ValueError(f"Existing results at {directory} use another configuration")
                continue
            with TemporaryDirectory(prefix=f".fit-{seed}-", dir=runs) as temporary:
                work = Path(temporary) / "fit"
                keras.backend.clear_session()
                run_seed(reference, work, seed, input_names=ATTENTION_INPUTS,
                         build_model=partial(build_candidate, variant),
                         model_ids=(model_id,), hybrid_flags=(True,))
                work.rename(directory)


if __name__ == "__main__":
    main()
