"""Evaluate the completed-season thirds and the 2026–27 opening used in the final report."""

import argparse
import json

import numpy as np
import pandas as pd

from .opening_original_ensemble_report import FIVE_RUNS
from .opening_preseason_report import (
    ASOF_DATA, ASOF_FITS, ATTENTION_INPUTS, FOLDS, TARGET, paired_intervals, read_partition, score_forward_models,
)
from .opening_rapm import fit_rapm, raw_stints
from .opening_standalone_fit import ROOT as OPENING_STANDALONE
from .opening_standalone_report import score_standalone
from .same_season import FULL_HISTORY_ROOT, ROOT as SAME_SEASON


THIRDS = SAME_SEASON.with_name("same_season_thirds")
OUTPUT = SAME_SEASON.with_name("report_evaluation")
FULL_HISTORY_OUTPUT = OUTPUT.with_name("report_evaluation_full_history")
TANH = "forward/tanh_q"
ORIGINAL_RUNS = {seed: f"{run}/original" for seed, run in FIVE_RUNS.items()}
THIRDS_RUNS = {**ORIGINAL_RUNS, TANH: TANH}
MODELS = {"ridge": "ridge", "single": 42, "two": "ensemble", "five": "five", "tanh": TANH}


def evaluate(season, raw, *, historical_root=THIRDS, models=MODELS):
    if season == TARGET:
        data = ASOF_DATA / season / "data"
        fit_dir = ASOF_FITS / season
        standalone = OPENING_STANDALONE / "asof" / season
    else:
        data = historical_root / "asof" / season / "data"
        fit_dir = historical_root / "fits" / season
        standalone = historical_root / "standalone/asof" / season
    test = read_partition(data, "test", ATTENTION_INPUTS)
    games = pd.read_parquet(data / "games.parquet").sort_values("row")
    test_games = games.loc[games.partition.eq("test")]
    np.testing.assert_array_equal(test_games.game_id, test["game_id"])
    np.testing.assert_array_equal(test_games.home_points - test_games.away_points, test["margin"])
    if season != TARGET:
        expected = pd.read_parquet(historical_root / "strict" / season / "data/games.parquet")
        pd.testing.assert_frame_equal(games.sort_values("game_id"), expected.sort_values("game_id"), check_index_type=False)

    if "tanh" in models:
        options = {} if season == TARGET else {"runs": THIRDS_RUNS}
    else:
        options = {"runs": ORIGINAL_RUNS, "allow_extra_runs": True}
    forward, margins = score_forward_models(data, fit_dir, test, **options)
    results = {name: np.column_stack((forward[key], margins[key][:, 1])) for name, key in models.items()}
    results["standalone"] = score_standalone(data, standalone, test)["standalone"]
    rapm, rapm_info, rapm_predictions = fit_rapm(season, raw, data)
    np.testing.assert_array_equal(rapm_predictions.game_id, test["game_id"])
    results["rapm"] = rapm[:, :3]

    predictions = test_games[["game_id", "game_date", "season"]].reset_index(drop=True).assign(actual_margin=test["margin"])
    for name, rows in results.items():
        correct, loss, near = rows.T
        probability = np.where(test["home_win"], np.exp(-loss), -np.expm1(-loss))
        np.testing.assert_array_equal((probability > 0.5) == test["home_win"], correct)
        predictions[f"{name}_home_probability"] = probability
        predictions[f"{name}_correct"] = correct.astype(bool)
        predictions[f"{name}_loss"] = loss
        predictions[f"{name}_near"] = near.astype(bool)

    train_end = json.loads((fit_dir / "ridge/result.json").read_text())
    splits = {name: {"games": len(part), "start": part.game_date.min(), "end": part.game_date.max(),
                     "season_games": int(part.season.eq(season).sum())}
              for name, part in games.groupby("partition", sort=False)}
    errors = {"ridge_mae": margins["ridge"][:, 2].mean(), "five_mae": margins["five"][:, 2].mean(),
              "five_rmse": np.sqrt(np.mean(margins["five"][:, 2] ** 2)),
              "rapm_rmse": np.sqrt(np.mean((rapm_predictions.rapm_margin - test["margin"]) ** 2))}
    field_names = ("train_games", "validation_games", "test_games", "training_stints", "penalty", "half_life",
                   "probability_scale", "unseen_players", "unseen_minutes_share")
    rapm_config = {k: v.item() if isinstance(v, np.generic) else v for k, v in zip(field_names, rapm_info, strict=True)}
    detail = {"splits": splits, "attention_training_games": train_end["hybrid_training_games"],
              "errors": errors, "rapm": rapm_config}
    return predictions, detail


def summarize(folds, *, models=MODELS):
    metrics = {}
    for model in (*models, "standalone", "rapm"):
        columns = [f"{model}_{metric}" for metric in ("correct", "near", "loss")]
        means = np.mean([fold[columns].to_numpy(dtype=float).mean(axis=0) for fold in folds], axis=0)
        brier = np.mean([((fold[f"{model}_home_probability"] - fold.actual_margin.gt(0)) ** 2).mean()
                         for fold in folds])
        metrics[model] = {"accuracy": means[0], "near": means[1], "loss": means[2], "brier": brier,
                          "correct": sum(int(fold[columns[0]].sum()) for fold in folds),
                          "near_correct": sum(int(fold[columns[1]].sum()) for fold in folds)}
    contrasts = {}
    for baseline in (name for name in metrics if name != "five"):
        differences = [np.column_stack([
            100 * (fold.five_correct.astype(float) - fold[f"{baseline}_correct"]),
            100 * (fold.five_near.astype(float) - fold[f"{baseline}_near"]),
            fold[f"{baseline}_loss"] - fold.five_loss,
        ]) for fold in folds]
        contrasts[baseline] = dict(zip(("accuracy_pp", "near_pp", "loss_reduction"),
                                       paired_intervals(differences), strict=True))
    return {"games": sum(len(fold) for fold in folds), "metrics": metrics, "five_vs": contrasts,
            "home_pick_accuracy": float(np.mean([fold.actual_margin.gt(0).mean() for fold in folds]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-history", action="store_true", help="Evaluate the fits trained on all preceding games")
    args = parser.parse_args()
    historical_root = FULL_HISTORY_ROOT if args.full_history else THIRDS
    output = FULL_HISTORY_OUTPUT if args.full_history else OUTPUT
    models = {name: key for name, key in MODELS.items() if not args.full_history or name != "tanh"}
    raw = raw_stints()
    predictions, details = {}, {}
    for season in (*FOLDS, TARGET):
        predictions[season], details[season] = evaluate(season, raw, historical_root=historical_root, models=models)
        details[season].update(summarize([predictions[season]], models=models))
        print(season, details[season]["splits"], flush=True)

    output.mkdir(exist_ok=True, parents=True)
    pd.concat(predictions.values(), ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    summary = {"seasons": details, "completed_seasons": summarize([predictions[season] for season in FOLDS], models=models),
               "opening": summarize([predictions[TARGET]], models=models)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
