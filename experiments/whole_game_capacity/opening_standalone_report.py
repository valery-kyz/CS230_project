"""Compare standard standalone co-play with the saved ridge models on matched openings."""

import json
from pathlib import Path

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, CoplayBackbone
from nba_lineup_demo.train import BATCH_SIZE, LEARNING_RATE
from ..whole_game_attention_comparison import archived_predictions, read_partition, score
from ..whole_game_teammate_pre_norm.forward import load_panel
from ..whole_game_training_seasons.ridge_overlap_report import score_predictions
from .opening_asof_data import fingerprint, load_feature_plan
from .opening_preseason_report import (
    ARMS, ASOF, ASOF_DATA, FINAL, TARGET, ensemble_logit, opening_histories, preseason_panel, score_forward_models,
)
from .opening_season_end_report import FOLDS, check_panels
from .opening_standalone_fit import ROOT, SEEDS
from .opening_tanh_report import paired_intervals


REPORT = Path(__file__).with_name("OPENING_STANDALONE.md")
POLICIES = {ASOF: "asof", FINAL: "final"}
CONTROLS = {
    "ridge": "Ridge",
    42: "Original ridge + co-play, seed 42",
    "ensemble": "Ridge + co-play, two seeds",
    "five": "Ridge + co-play, five seeds",
    "forward/tanh_q": "Ridge + two-layer query + tanh",
    "forward_qk_l2_0p0001/key_mlp": "Ridge + ReLU key with L2",
}
STANDALONE = {"standalone": "Standalone co-play, two seeds",
              **{f"standalone_{seed}": f"Standalone co-play, seed {seed}" for seed in SEEDS}}
MODELS = {**CONTROLS, **STANDALONE}


def score_standalone(data, fit_dir, test):
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data_hash = fingerprint(manifest_path)
    validation = read_partition(data, "validation", ATTENTION_INPUTS)
    if np.intersect1d(validation["game_id"], test["game_id"]).size:
        raise ValueError(f"Standalone validation overlaps the evaluation games at {data}")
    validation_scores, test_scores = {}, {}
    for seed in SEEDS:
        run = fit_dir / f"seed_{seed}"
        settings = json.loads((run / "result.json").read_text())
        if (settings["model"] != run.name or settings["training_seed"] != seed
                or settings["batch_size"] != BATCH_SIZE or settings["learning_rate"] != LEARNING_RATE
                or settings["epochs"] != 150 or settings["data_manifest_sha256"] != data_hash
                or settings["protocol"]["train_game_ids_sha256"] != manifest["partitions"]["train"]["ordered_ids_sha256"]):
            raise ValueError(f"Unexpected standalone training configuration at {run}")
        history = json.loads((run / "history.json").read_text())
        chosen_epoch = int(np.argmin(history["val_loss"])) + 1
        if chosen_epoch != settings["selected_epoch"] or chosen_epoch != history["selected_epoch"]:
            raise ValueError(f"Unexpected validation checkpoint at {run}")
        model = keras.saving.load_model(run / "model.keras", compile=False)
        backbone = model.get_layer("coplay_backbone")
        if (type(backbone) is not CoplayBackbone or backbone.zero_output or backbone.teammate_overlap_fraction
                or backbone.normalize_teammate_score_inputs or backbone.teammate_qk_l2 or backbone.teammate_row_l2):
            raise ValueError(f"Unexpected standalone architecture at {run}")
        saved = archived_predictions(fit_dir, run.name, "validation", validation)
        np.testing.assert_array_equal(saved.actual_margin, validation["margin"])
        fresh = score(model, validation, ATTENTION_INPUTS)
        np.testing.assert_allclose(fresh["logit"], saved.logit, rtol=1e-6, atol=3e-5)
        np.testing.assert_allclose(settings["validation"]["win_log_loss"], history["val_loss"][chosen_epoch - 1],
                                   rtol=0, atol=2e-6)
        validation_scores[seed] = saved.logit.to_numpy()
        test_scores[seed] = score(model, test, ATTENTION_INPUTS)["logit"]
    validation_scores["standalone"] = ensemble_logit(validation_scores, SEEDS)
    test_scores["standalone"] = ensemble_logit(test_scores, SEEDS)
    results = {}
    for key, logits in test_scores.items():
        _, margins = score_predictions(validation_scores[key], validation["margin"], logits, test["margin"])
        loss = np.logaddexp(0., np.where(test["home_win"], -logits, logits))
        if not np.isfinite(loss).all():
            raise ValueError(f"Nonfinite standalone results in {fit_dir}")
        label = f"standalone_{key}" if isinstance(key, int) else key
        results[label] = np.column_stack((margins[:, 0], loss, margins[:, 1]))
    return results


def evaluate(label, season, panel):
    data_root, hybrid_root = ARMS[label]
    data = data_root / season / "data"
    results, margins = score_forward_models(data, hybrid_root / season, panel)
    compared = {key: np.column_stack((results[key], margins[key][:, 1])) for key in CONTROLS}
    return {**compared, **score_standalone(data, ROOT / POLICIES[label] / season, panel)}


def average(openings):
    return np.mean([scores.mean(axis=0) for scores in openings], axis=0)


def format_metrics(values):
    accuracy, loss, including_misses = values
    return f"{accuracy:.2%} / {loss:.4f} / {including_misses:.2%}"


def report(historical, newest, transfer):
    lines = [
        "# Standalone co-play on the matched season openings", "",
        "The selected standalone recipe averages the win probabilities of two fits of the original "
        "co-play architecture, using seeds 42 and 142. The recipe follows the "
        "[earlier chronological and standalone results](STANDALONE.md). Each fit uses the same "
        "outer training partition, inputs, and validation games as its comparison models. The "
        "standalone branch trains on the entire partition. The hybrids use 2017–18 to initialize "
        "ridge before learning their neural corrections. Validation log loss selects checkpoints.", "",
        "Each cell gives winner accuracy, binary log loss, and accuracy including five-point "
        "near misses. A wrong winner counts as a near miss when the predicted point margin is "
        "within five points of the actual margin. Positive margin multipliers are fit on earlier "
        "validation games using each predictor's own score. For ensembles, the score is the logit "
        "of the average win probability.", "",
        "Minutes and court overlap come from completed games. Same-season final profiles also "
        "include box-score information through the end of the game’s season. These openings have "
        "appeared in earlier experiments.", "",
    ]
    for label in ARMS:
        lines += [f"## Earlier three openings with {label.lower()} profiles", "",
                  "| Model | Equal-season mean | " + " | ".join(FOLDS) + " |",
                  "| --- |" + " ---: |" * (len(FOLDS) + 1)]
        for key, name in MODELS.items():
            scores = [historical[label, season][key] for season in FOLDS]
            cells = [format_metrics(average(scores)), *(format_metrics(v.mean(axis=0)) for v in scores)]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## The 2026–27 opening", "",
              "The newest fits trained through Jan 22, 2026. The two matched transfer columns use the "
              "same training games through Jan 24, 2025. All three columns use 2025–26 regular-season "
              "profiles on the opening games and the established date-aware fallback for absent profiles.", "",
              "| Model | Newest game-date fit | Matched game-date training | Matched season-end training |",
              "| --- | ---: | ---: | ---: |"]
    for key, name in MODELS.items():
        cells = [format_metrics(group[key].mean(axis=0)) for group in (newest, transfer[ASOF], transfer[FINAL])]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Standalone ensemble relative to ridge and the ridge ensemble", "",
              "Differences subtract the named reference from the standalone ensemble. Accuracy changes "
              "are in percentage points. Intervals resample paired games within openings and hold "
              "the trained checkpoints fixed.", "",
              "| Games | Reference | Accuracy change (95% interval) | Log-loss change (95% interval) | "
              "Accuracy with near misses, change (95% interval) |",
              "| --- | --- | ---: | ---: | ---: |"]
    blocks = {
        "Earlier three, game-date profiles": [historical[ASOF, season] for season in FOLDS],
        "Earlier three, season-end profiles": [historical[FINAL, season] for season in FOLDS],
        "2026–27, newest game-date fit": [newest],
        "2026–27, matched game-date training": [transfer[ASOF]],
        "2026–27, matched season-end training": [transfer[FINAL]],
    }
    for label, cohorts in blocks.items():
        for key in ("ridge", "ensemble", "five"):
            changes = paired_intervals([group["standalone"] - group[key] for group in cohorts])
            cells = [f"{mean*scale:+.{places}f} ({low*scale:+.{places}f}, {high*scale:+.{places}f})"
                     for (mean, low, high), scale, places in zip(changes, (100, 1, 100), (2, 4, 2), strict=True)]
            lines.append(f"| {label} | {CONTROLS[key]} | " + " | ".join(cells) + " |")
    lines += ["", "## Reproduction", "",
              "First prepare the matched [game-date and season-end inputs and ridge fits](OPENING_SEASON_END.md#reproduction).", "",
              "```sh", "export PYTHONPATH=project_demo:.",
              "export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for season in 2023-24 2024-25 2025-26 2026-27; do",
              "  for seed in 42 142; do",
              '    .venv/bin/python -m experiments.whole_game_capacity.opening_standalone_fit --season "$season" --profiles asof --seed "$seed"',
              '    if [ "$season" != 2026-27 ]; then',
              '      .venv/bin/python -m experiments.whole_game_capacity.opening_standalone_fit --season "$season" --profiles final --seed "$seed"',
              "    fi", "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_standalone_report", "```", ""]
    return "\n".join(lines)


def main():
    latest = FOLDS[-1]
    games, profiles = load_panel()
    plan = load_feature_plan()
    missing, bank = opening_histories(games, plan)
    reference = read_partition(ASOF_DATA / TARGET / "data", "test", ATTENTION_INPUTS)
    newest = evaluate(ASOF, TARGET, reference)
    historical, transfers = {}, {}
    for season in reversed(FOLDS):
        check_panels(season)
        for label, (data_root, _) in ARMS.items():
            data = data_root / season / "data"
            panel = read_partition(data, "test", ATTENTION_INPUTS)
            historical[label, season] = evaluate(label, season, panel)
            if season == latest:
                panel, _ = preseason_panel(season, data, games, profiles, reference, missing[season], bank, plan)
                transfers[label] = evaluate(label, season, panel)
            print(f"Verified {season}, {label}", flush=True)
    REPORT.write_text(report(historical, newest, transfers))
    print(REPORT)


if __name__ == "__main__":
    main()
