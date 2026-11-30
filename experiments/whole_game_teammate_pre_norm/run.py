"""Fit the ridge hybrid with LayerNorm before the teammate Q and K projections."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from ..whole_game_attention_comparison import REFERENCE, run_seed


MODEL = "ridge_teammate_pre_norm"
OUTPUT = Path(__file__).resolve().parent / "outputs"


def build_model(width, home_bias, ridge_model):
    return build_ridge_coplay_attention(width, ridge_model, normalize_teammate_score_inputs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / f"seed_{args.seed}"
    if destination.exists():
        parser.error(f"A run already exists at {destination}")
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        work = Path(temporary) / "fit"
        run_seed(REFERENCE, work, args.seed, input_names=ATTENTION_INPUTS,
                 build_model=build_model, model_ids=(MODEL,), hybrid_flags=(True,))
        work.rename(destination)


if __name__ == "__main__":
    main()
