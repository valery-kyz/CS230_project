"""Score the date-split standalone ensemble, verify its export, and report game-level results."""

import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from .chronological_data import DATA, read_development


HERE = Path(__file__).resolve().parent
SEEDS = (42, 142)


def wilson_interval(correct, games):
    z = NormalDist().inv_cdf(.975)
    p = correct / games
    denominator = 1 + z**2 / games
    center = (p + z**2 / (2 * games)) / denominator
    half_width = z * sqrt(p * (1 - p) / games + z**2 / (4 * games**2)) / denominator
    return [max(0., center - half_width), min(1., center + half_width)]


def evaluate(models, data, game_dates):
    ids = pd.Index(data["game_id"], name="game_id")
    if not ids.is_unique or len(ids) != len(game_dates) or set(ids) != set(game_dates.index):
        raise ValueError("Game IDs differ from the expected panel")
    labels = np.asarray(data["home_win"], dtype=bool)
    np.testing.assert_array_equal(labels, np.asarray(data["margin"]) > 0)
    frame = pd.DataFrame({"game_date": game_dates.loc[ids].to_numpy(),
                          "home_win": labels, "actual_margin": data["margin"]}, index=ids)
    results = {}
    for name, model in models.items():
        logits, probabilities, winners = outcome(score(model, data, ATTENTION_INPUTS))
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite predictions for {name}")
        frame[f"{name}_home_win_probability"] = probabilities
        correct = int((winners == labels).sum())
        results[name] = {"correct": correct, "accuracy": correct / len(ids),
                         "log_loss": float(np.logaddexp(0., np.where(labels, -logits, logits)).mean())}
    expected = (frame.seed_42_home_win_probability + frame.seed_142_home_win_probability) * .5
    np.testing.assert_allclose(expected, frame.ensemble_home_win_probability, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(expected > .5, frame.ensemble_home_win_probability > .5)
    return frame, {"games": len(ids), "first_date": str(frame.game_date.min()),
                   "last_date": str(frame.game_date.max()), "models": results}


def markdown(result):
    valid, test = result["validation"], result["test"]
    train = result["training"]
    epochs = result["selected_epochs"]
    home = test["always_home"]
    low, high = test["ensemble_accuracy_95pct_wilson_interval"]
    lines = ["# Chronological standalone attention evaluation", "",
             f"Both models trained on {train['games']:,} games from {train['first_date']} through {train['last_date']}. "
             f"The {valid['games']:,} games from {valid['first_date']} through {valid['last_date']} supplied "
             "the validation win log loss for checkpoint selection. "
             f"The selected epochs were {epochs['42']} for seed 42 and {epochs['142']} for seed 142. "
             "The ensemble takes the arithmetic mean of the two home-win probabilities.", "",
             "The player inputs use previous-season regular-season profiles. Missing profiles use the model's "
             "missing-value representation. Only historical training data were used to fit preprocessing. "
             "Player minutes and shared court time come from the completed game, so these scores describe "
             "retrospective winner prediction.", "",
             "| Model | 2025–26 validation correct | Accuracy | Log loss | 2026–27 correct | Accuracy | Log loss |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("seed_42", "Seed 42"), ("seed_142", "Seed 142"), ("ensemble", "Two-model ensemble")):
        v, t = valid["models"][key], test["models"][key]
        lines.append(f"| {label} | {v['correct']:,} / {valid['games']:,} | {v['accuracy']:.2%} | {v['log_loss']:.4f} "
                     f"| {t['correct']} / {test['games']} | {t['accuracy']:.2%} | {t['log_loss']:.4f} |")
    lines += ["", f"The 2026–27 regular-season panel runs from {test['first_date']} through {test['last_date']}. "
              f"The ensemble accuracy has a 95% Wilson interval of {low:.1%} to {high:.1%} "
              f"under an independent-game approximation. Always picking the home team gave "
              f"{home['correct']} correct in {test['games']} games ({home['accuracy']:.2%}). "
              f"Prior-season profiles cover {test['profile_minute_coverage']:.1%} of test player minutes.", "",
              "Earlier experiments in this project also scored this 2026–27 panel. This training run used it "
              "only for final evaluation. Both ensemble members scored each game once. "
              "[Machine-readable measurements](chronological.json) · "
              "[Individual 2026–27 game predictions](artifacts/chronological_2026_27/predictions-test.parquet)", "",
              "## Reproduce", "",
              "Run from the repository root with the historical data and the 2026–27 snapshot.", "",
              "```sh",
              "export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              ".venv/bin/python -m experiments.whole_game_capacity.chronological_data",
              ".venv/bin/python -m experiments.whole_game_capacity.chronological_fit --seed 42",
              ".venv/bin/python -m experiments.whole_game_capacity.chronological_fit --seed 142",
              ".venv/bin/python -m experiments.whole_game_capacity.chronological_fit --export",
              ".venv/bin/python -m experiments.whole_game_capacity.chronological_report",
              "```", ""]
    return "\n".join(lines)


def main():
    runs = DATA.parent
    models, epochs = {}, {}
    for seed in SEEDS:
        directory = runs / f"seed_{seed}"
        epochs[str(seed)] = json.loads((directory / "result.json").read_text())["selected_epoch"]
        models[f"seed_{seed}"] = keras.saving.load_model(directory / "model.keras", compile=False)
    models["ensemble"] = keras.saving.load_model(runs / "ensemble/model.keras", compile=False)

    games = pd.read_parquet(DATA / "games.parquet").set_index("game_id", verify_integrity=True)
    validation = read_development(DATA)
    valid_dates = games.loc[games.season == "2025-26", "game_date"]
    train_dates = games.loc[~games.season.eq("2025-26"), "game_date"]
    panel, profiles = load_panel()
    test, coverage = build_panel(DATA, panel, profiles)
    test_dates = pd.Series({game["game_id"]: game["game_date"] for game, *_ in panel}, name="game_date")
    if not train_dates.max() < valid_dates.min() <= valid_dates.max() < test_dates.min():
        raise ValueError("Training, validation and test dates cross chronological boundaries")
    valid_frame, valid_stats = evaluate(models, validation, valid_dates)
    test_frame, test_stats = evaluate(models, test, test_dates)
    correct = int(test_frame.home_win.sum())
    test_stats.update(always_home={"correct": correct, "accuracy": correct / len(test_frame)},
                      profile_minute_coverage=coverage,
                      ensemble_accuracy_95pct_wilson_interval=wilson_interval(
                          test_stats["models"]["ensemble"]["correct"], len(test_frame)))

    result = {"training": {"games": len(train_dates), "first_date": str(train_dates.min()),
                           "last_date": str(train_dates.max())},
              "selected_epochs": epochs, "validation": valid_stats, "test": test_stats}
    for name, frame in (("validation", valid_frame), ("test", test_frame)):
        frame.reset_index().to_parquet(runs / f"predictions-{name}.parquet", index=False)
    _write_json(HERE / "chronological.json", result)
    (HERE / "CHRONOLOGICAL.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
