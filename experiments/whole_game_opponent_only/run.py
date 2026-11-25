"""Compare opponent-only attention against the archived two-stage reference."""

from ..whole_game_attention_comparison import main
from .model import ATTENTION_INPUTS, build_opponent_only


if __name__ == "__main__":
    main(__doc__, input_names=ATTENTION_INPUTS, build_model=build_opponent_only,
         model_ids=("opponent_only_attention", "ridge_opponent_only_attention"))
