"""Train attention corrections with forward-only or matched shuffled ridge offsets."""

import argparse
from functools import partial
from hashlib import sha256

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import SCORER_DROPOUT, build_ridge_coplay_attention
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE, SEED
from .fit_demo_splits import fresh_ridge
from .midseason_fit import fit_hybrid, fit_prepared
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_forward_ridge import ROOT, FINAL_DATA_ROOT, FINAL_RUN_ROOT, WARMUP_SEASON
from .teammate_projection_model import build_projection_hybrid


POLICIES = ("forward", "shuffled_matched")
MODELS = ("original", "tanh_q", "key_mlp")


def train(season, policy, model, *, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, scorer_dropout=SCORER_DROPOUT,
          teammate_qk_l2=0.0, teammate_row_l2=0.0, training_seed=SEED, data_root=ASOF_ROOT, run_root=ROOT,
          warmup_season=WARMUP_SEASON):
    if type(training_seed) is not int or not 0 <= training_seed < 2**32:
        raise ValueError("Training seed must be an integer in [0, 2**32)")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    if not 0 <= scorer_dropout < 1:
        raise ValueError("Scorer dropout must be at least zero and less than one")
    if not np.isfinite(teammate_qk_l2) or teammate_qk_l2 < 0:
        raise ValueError("Query/key L2 coefficient must be finite and nonnegative")
    if not np.isfinite(teammate_row_l2) or teammate_row_l2 < 0:
        raise ValueError("Teammate row L2 coefficient must be finite and nonnegative")
    source = data_root / season / "data"
    games = pd.read_parquet(source / "games.parquet", filters=[("partition", "==", "train")]).sort_values("row")
    warmup = games.season.eq(warmup_season).to_numpy()
    start = int(warmup.sum())
    if not 0 < start < len(games) or not np.array_equal(warmup, np.arange(len(games)) < start):
        raise ValueError("The warm-up games must form a nonempty initial training interval")
    np.testing.assert_array_equal(games.row, np.arange(len(games)))
    subset = games.iloc[start:]
    folder = run_root / season
    ridge_dir = folder / "ridge"
    run = policy if learning_rate == LEARNING_RATE else f"{policy}_lr_{str(learning_rate).replace('.', 'p')}"
    if batch_size != BATCH_SIZE:
        run += f"_batch_{batch_size}"
    if scorer_dropout != SCORER_DROPOUT:
        run += f"_scorer_dropout_{str(scorer_dropout).replace('.', 'p')}"
    if teammate_qk_l2:
        run += f"_qk_l2_{str(teammate_qk_l2).replace('.', 'p')}"
    if teammate_row_l2:
        run += f"_attention_l2_{str(teammate_row_l2).replace('.', 'p')}"
    if training_seed != SEED:
        run += f"_seed_{training_seed}"
    target = folder / run / model
    target.parent.mkdir(parents=True, exist_ok=True)
    protocol = {
        "ridge_offsets": policy, "season": season, "warmup_season": warmup_season,
        "ridge_train_games": len(games), "attention_train_games": len(subset),
        "attention_first_date": str(subset.game_date.iloc[0]), "attention_last_date": str(subset.game_date.iloc[-1]),
        "attention_game_ids_sha256": sha256("\n".join(subset.game_id).encode()).hexdigest(),
    }
    if scorer_dropout != SCORER_DROPOUT:
        protocol["scorer_dropout"] = scorer_dropout
    if teammate_qk_l2:
        protocol["teammate_qk_l2"] = teammate_qk_l2
    if teammate_row_l2:
        protocol["teammate_row_l2"] = teammate_row_l2
    if policy == "forward":
        protocol["forward_offsets_sha256"] = sha256((ridge_dir / "offsets.parquet").read_bytes()).hexdigest()
        protocol["forward_model_sha256"] = sha256((ridge_dir / "model.keras").read_bytes()).hexdigest()

    def fit(training, validation, work, config):
        np.testing.assert_array_equal(training["game_id"], games.game_id)
        selected = {name: values[start:] for name, values in training.items()}
        if policy == "forward":
            offsets = pd.read_parquet(ridge_dir / "offsets.parquet").sort_values("row")
            np.testing.assert_array_equal(offsets.row, subset.row)
            np.testing.assert_array_equal(offsets.game_id, selected["game_id"])
            np.testing.assert_array_equal(offsets.game_date.astype(str), subset.game_date.astype(str))
            np.testing.assert_array_equal(offsets.actual_margin, selected["margin"])
            np.testing.assert_array_equal(offsets.home_win, selected["home_win"])
            frozen = keras.saving.load_model(ridge_dir / "model.keras", compile=False)
            logits = offsets.ridge_offset.to_numpy(dtype=np.float64)[:, None]
        else:
            frozen, all_offsets = fresh_ridge(training, config["training_seed"], training["home"].shape[1])
            logits = all_offsets[start:]
        builder = (build_ridge_coplay_attention if model == "original"
                   else partial(build_projection_hybrid, model))
        builder = partial(builder, scorer_dropout=scorer_dropout, teammate_qk_l2=teammate_qk_l2,
                          teammate_row_l2=teammate_row_l2)
        fit_hybrid(selected, validation, work, config, build_model=builder, prepared_ridge=(frozen, logits))

    fit_prepared(source, target, training_seed, fit, protocol=protocol, learning_rate=learning_rate, batch_size=batch_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=FOLDS, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--scorer-dropout", type=float, default=SCORER_DROPOUT)
    parser.add_argument("--teammate-qk-l2", type=float, default=0.0)
    parser.add_argument("--teammate-row-l2", type=float, default=0.0)
    parser.add_argument("--training-seed", type=int, default=SEED)
    parser.add_argument("--season-final", action="store_true", help="Use same-season final snapshots on completed folds")
    args = parser.parse_args()
    if args.season_final and args.season == FOLDS[-1]:
        parser.error("The current season's final player profiles are unavailable")
    roots = {"data_root": FINAL_DATA_ROOT, "run_root": FINAL_RUN_ROOT} if args.season_final else {}
    train(args.season, args.policy, args.model, learning_rate=args.learning_rate, batch_size=args.batch_size,
          scorer_dropout=args.scorer_dropout, teammate_qk_l2=args.teammate_qk_l2, teammate_row_l2=args.teammate_row_l2,
          training_seed=args.training_seed, **roots)
