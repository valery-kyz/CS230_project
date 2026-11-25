"""Compare parallel attention against the archived two-stage reference."""

from ..whole_game_attention_comparison import main
from .model import ATTENTION_INPUTS, build_parallel_attention


EXPERIMENT = {
    "input_names": ATTENTION_INPUTS,
    "build_model": build_parallel_attention,
    "model_ids": ("parallel_attention", "ridge_parallel_attention"),
}


if __name__ == "__main__":
    main(__doc__, **EXPERIMENT)
