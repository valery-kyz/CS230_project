"""Train the bounded teammate-attention variant on archived Keras splits."""

import argparse
from functools import partial
import json
from pathlib import Path

from ..whole_game_attention_comparison import BASELINES, REFERENCE, run_seed
from .model import build_normalized_attention, model_ids
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--teammate-time", choices=("observed", "mask-only"), default="observed")
    parser.add_argument("--hybrid-scales", choices=("fixed", "learned"),
                        help="Run just the hybrid, with either fixed scales or one learned scale per teammate head.")
    args = parser.parse_args()
    reference = args.reference.resolve()
    output = args.output_dir.resolve()
    if args.hybrid_scales:
        output /= f"{args.hybrid_scales}-scales"
    output /= args.teammate_time
    if output.is_relative_to(reference):
        parser.error("Choose an output directory outside the reference archive")
    use_shared_time = args.teammate_time == "observed"
    learn_head_scales = args.hybrid_scales == "learned"
    ids = model_ids(use_shared_time, learn_head_scales)
    hybrid_flags = (False, True)
    if args.hybrid_scales:
        ids = (ids[1],)
        hybrid_flags = (True,)
    build = partial(build_normalized_attention, use_shared_time=use_shared_time,
                    learn_head_scales=learn_head_scales)

    for seed in dict.fromkeys(args.seeds):
        directory = output / f"seed_{seed}"
        saved = directory / "comparison.json"
        if saved.is_file():
            result = json.loads(saved.read_text())
            if (result["seed"] != seed or Path(result["reference"]) != reference / f"seed_{seed}"
                    or set(result["models"]) != set(BASELINES + ids)):
                parser.error(f"Existing results at {directory} use another reference or variant")
        elif directory.exists():
            parser.error(f"Incomplete run at {directory}. Move it aside or use a fresh output directory")
        else:
            result = run_seed(reference, directory, seed, input_names=ATTENTION_INPUTS,
                              build_model=build, model_ids=ids, hybrid_flags=hybrid_flags)
        print(json.dumps(result["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
