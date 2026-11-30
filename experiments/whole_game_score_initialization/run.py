"""Train matched zero and Glorot scoring heads on the archived demo splits."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, run_seed


OUTPUT = Path(__file__).resolve().parent / "outputs"


def build_model(roster_width, _home_bias, ridge_model, *, initializer, seed, audit):
    training, inference = build_ridge_coplay_attention(roster_width, ridge_model)
    backbone = training.get_layer("coplay_backbone")
    score = backbone.scorer.get_layer("pair_score")
    kernel = score.kernel
    if tuple(kernel.shape) != (32, 1) or np.any(kernel.numpy()):
        raise ValueError("Expected the original zero-initialized 32-by-1 scoring kernel")

    # Use the same initial weights and dropout generators in both arms.
    # An explicit initializer seed isolates this draw from the training RNG.
    if initializer == "glorot":
        initializer_fn = keras.initializers.GlorotUniform(seed=seed)
        kernel.assign(initializer_fn(kernel.shape, dtype=kernel.dtype))
        score.kernel_initializer = initializer_fn
        backbone.zero_output = False

    shared_state = hashlib.sha256()
    for variable in backbone.variables:
        if variable is not kernel:
            shared_state.update(variable.numpy().tobytes())
    audit.update(shared_state_sha256=shared_state.hexdigest(),
                 initial_score_kernel_norm=float(np.linalg.norm(kernel.numpy())))
    return training, inference


def run_arm(reference, output, seed, initializer):
    seed_dir = output / f"seed_{seed}"
    seed_dir.mkdir(exist_ok=True, parents=True)
    destination = seed_dir / initializer
    if destination.exists():
        completed = json.loads((destination / "metrics.json").read_text())
        if (completed["seed"], completed["initializer"], completed["reference"]) != (
                seed, initializer, str(reference / f"seed_{seed}")):
            raise ValueError(f"Settings mismatch in {destination}")
        return

    with TemporaryDirectory(dir=seed_dir, prefix=f".{initializer}-") as temporary:
        work = Path(temporary) / "fit"
        audit = {}
        keras.backend.clear_session()
        result = run_seed(reference, work, seed, input_names=ATTENTION_INPUTS,
                          build_model=partial(build_model, initializer=initializer, seed=seed, audit=audit),
                          model_ids=(initializer,), hybrid_flags=(True,))
        arm = work / initializer
        history = json.loads((arm / "history.json").read_text())
        _write_json(arm / "metrics.json", {
            **{key: value for key, value in result.items() if key != "models"},
            "initializer": initializer, **audit, **result["models"][initializer],
            "initial_validation_loss": history["initial_validation_loss"],
            "completed_epochs": len(history["loss"]),
            "archived_zero_test": result["models"]["ridge_coplay_attention"]["test"],
        })
        arm.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument("--initializers", nargs="+", choices=("zero", "glorot"), default=["glorot", "zero"])
    args = parser.parse_args()
    reference, output = args.reference.resolve(), args.results.resolve()
    if output.is_relative_to(reference):
        parser.error("Choose an output directory outside the demo archive")
    for seed in dict.fromkeys(args.seeds):
        for initializer in dict.fromkeys(args.initializers):
            run_arm(reference, output, seed, initializer)
        runs = [output / f"seed_{seed}" / label / "metrics.json" for label in ("zero", "glorot")]
        if all(path.is_file() for path in runs):
            zero, glorot = (json.loads(path.read_text()) for path in runs)
            if (zero["shared_state_sha256"] != glorot["shared_state_sha256"]
                    or zero["initial_score_kernel_norm"] != 0
                    or glorot["initial_score_kernel_norm"] <= 0):
                raise ValueError(f"Unmatched initial model states for seed {seed}")


if __name__ == "__main__":
    main()
