"""Evaluate equal probability averages of original ridge + co-play checkpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, CoplayBackbone
from nba_lineup_demo.models.ridge import CORE_INPUTS
from ..whole_game_attention_comparison import archived_predictions, read_partition, score
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_asof_report import cell, reference_panel
from .opening_forward_ridge import ROOT, WARMUP_SEASON
from .opening_tanh_report import paired_intervals


HERE = Path(__file__).resolve().parent
RUNS = {42: "forward", 142: "forward_seed_142"}
FIVE_RUNS = {**RUNS, **{seed: f"forward_seed_{seed}" for seed in (242, 342, 442)}}
MODELS = {42: "Single, seed 42", 142: "Single, seed 142", "ensemble": "Two-seed ensemble"}


def compare(scores, labels):
    first, second = RUNS
    probabilities, results = {}, {}
    for seed, output in scores.items():
        np.testing.assert_allclose(output["base_logit"], scores[first]["base_logit"], rtol=0, atol=1e-9)
        logits, probabilities[seed], picks = outcome(output)
        losses = np.logaddexp(0, np.where(labels, -logits, logits))
        results[seed] = np.column_stack((picks == labels, losses))
    groups = {"ensemble": RUNS}
    if set(scores) == set(FIVE_RUNS):
        groups["five"] = FIVE_RUNS
    for name, members in groups.items():
        mean_probability = np.mean([probabilities[seed] for seed in members], axis=0)
        # Average the probabilities assigned to the true outcome in log space.
        log_true = np.stack([-results[seed][:, 1] for seed in members])
        ensemble_loss = np.log(len(members)) - np.logaddexp.reduce(log_true, axis=0)
        results[name] = np.column_stack(((mean_probability > 0.5) == labels, ensemble_loss))
    base, _, base_picks = outcome({"logit": scores[first]["base_logit"]})
    results["ridge"] = np.column_stack((base_picks == labels, np.logaddexp(0, np.where(labels, -base, base))))
    if not all(np.isfinite(rows).all() for rows in results.values()):
        raise ValueError("Found nonfinite ensemble or individual results")
    disagreement = int(np.count_nonzero(results[first][:, 0] != results[second][:, 0]))
    return results, disagreement


def score_members(season, runs, *, data_root=ASOF_ROOT, fit_root=ROOT, reference=None,
                  warmup_season=WARMUP_SEASON):
    """Replay the saved fits on their aligned validation and test games."""
    data_dir = data_root / season / "data"
    games = pd.read_parquet(data_dir / "games.parquet").sort_values("row")
    if games.game_id.duplicated().any():
        raise ValueError(f"Duplicate game IDs in {season}")
    validation = read_partition(data_dir, "validation", ATTENTION_INPUTS)
    opening = read_partition(data_dir, "test", ATTENTION_INPUTS)
    if reference is None:
        reference = reference_panel(season)
    np.testing.assert_array_equal(validation["game_id"], games.loc[games.partition.eq("validation"), "game_id"])
    np.testing.assert_array_equal(opening["game_id"], reference.game_id)
    np.testing.assert_array_equal(opening["margin"], reference.margin)
    np.testing.assert_array_equal(opening["home_win"], reference.margin > 0)
    training = games.loc[games.partition.eq("train") & games.season.ne(warmup_season)]
    season_dir = fit_root / season
    expected_protocol = {
        "ridge_offsets": "forward",
        "attention_game_ids_sha256": sha256("\n".join(training.game_id).encode()).hexdigest(),
        "forward_offsets_sha256": sha256((season_dir / "ridge/offsets.parquet").read_bytes()).hexdigest(),
        "forward_model_sha256": sha256((season_dir / "ridge/model.keras").read_bytes()).hexdigest(),
    }
    manifest_hash = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    frozen = keras.saving.load_model(season_dir / "ridge/model.keras", compile=False)
    frozen_val = score(frozen, validation, CORE_INPUTS)["logit"]
    frozen_open = score(frozen, opening, CORE_INPUTS)["logit"]
    opening_scores, validation_scores, protocols = {}, {}, []
    for seed, run in runs.items():
        directory = season_dir / run / "original"
        config = json.loads((directory / "result.json").read_text())
        protocol = config["protocol"]
        if (config["model"] != "original" or config["training_seed"] != seed
                or config["batch_size"] != 64 or config["learning_rate"] != 0.001 or config["epochs"] != 150
                or config["data_manifest_sha256"] != manifest_hash
                or any(protocol[key] != value for key, value in expected_protocol.items())):
            raise ValueError(f"Unexpected data or training configuration for {directory}")
        protocols.append(protocol)
        model = keras.saving.load_model(directory / "model.keras", compile=False)
        backbone = model.get_layer("coplay_backbone")
        if (type(backbone) is not CoplayBackbone or not backbone.zero_output
                or backbone.teammate_overlap_fraction or backbone.normalize_teammate_score_inputs
                or backbone.teammate_qk_l2 or backbone.teammate_row_l2 or backbone.scorer_dropout != 0.25):
            raise ValueError(f"Expected original attention architecture for {directory}")
        opening_scores[seed] = score(model, opening, ATTENTION_INPUTS)
        validation_scores[seed] = score(model, validation, ATTENTION_INPUTS)
        archive = archived_predictions(directory.parent, "original", "validation", validation)
        np.testing.assert_array_equal(archive.actual_margin, validation["margin"])
        # Float32 attention reductions can differ slightly with TensorFlow's CPU thread count.
        np.testing.assert_allclose(validation_scores[seed]["total_logit"], archive.total_logit,
                                   rtol=1e-6, atol=3e-5)
        for output, reference_base in ((opening_scores[seed], frozen_open), (validation_scores[seed], frozen_val)):
            np.testing.assert_allclose(output["base_logit"], reference_base, rtol=0, atol=1e-9)
            np.testing.assert_allclose(output["total_logit"], reference_base + output["correction_logit"],
                                       rtol=0, atol=1e-9)
        history = json.loads((directory / "history.json").read_text())
        epoch_losses = np.r_[history["initial_validation_loss"], history["val_loss"]]
        epoch = config["selected_epoch"]
        if epoch != history["selected_epoch"] or epoch != np.argmin(epoch_losses):
            raise ValueError(f"Expected minimum-validation-loss epoch for {directory}")
        logits = validation_scores[seed]["total_logit"]
        replay_loss = np.logaddexp(0, np.where(validation["home_win"], -logits, logits)).mean()
        np.testing.assert_allclose(replay_loss, epoch_losses[epoch], rtol=0, atol=2e-6)
    if any(protocol != protocols[0] for protocol in protocols[1:]):
        raise ValueError(f"Training protocols differ in {season}")
    return {"test": (opening, opening_scores), "validation": (validation, validation_scores)}


def evaluate(season, runs=RUNS, *, data_root=ASOF_ROOT, fit_root=ROOT):
    partitions = score_members(season, runs, data_root=data_root, fit_root=fit_root)
    return {("Opening" if name == "test" else "Validation"): compare(scores, panel["home_win"])
            for name, (panel, scores) in partitions.items()}


def report(folds):
    lines = [
        "# Averaging two seeds of the original ridge + co-play model", "",
        "Each fold uses the same training games, validation games, frozen ridge model and chronological "
        "ridge training offsets for both copies. The neural training seed changes from 42 to 142. Each copy "
        "uses its own minimum-validation-loss checkpoint. The ensemble assigns equal weight to each "
        "checkpoint’s home-win probability for the same game.", "",
        "## Season-opening games", "",
        "Each cell gives correct picks, accuracy and log loss. The earlier mean gives each of the three "
        "previous openings equal weight. These games use actual minutes and court overlap from completed "
        "games. All four openings have been examined during project development.", "",
    ]
    for split in ("Opening", "Validation"):
        if split == "Validation":
            lines += ["", "## Validation games", "",
                      "Each fold used this earlier chronological block for checkpoint selection.", ""]
        lines += ["| Model | Earlier mean accuracy / log loss | " + " | ".join(FOLDS) + " |",
                  "| --- | ---: |" + " ---: |" * len(FOLDS)]
        for key, label in MODELS.items():
            rows = [folds[s][split][0][key] for s in FOLDS]
            acc, loss = np.mean([arr.mean(axis=0) for arr in rows[:-1]], axis=0)
            lines.append(f"| {label} | {acc:.2%} / {loss:.4f} | " + " | ".join(cell(arr) for arr in rows) + " |")
        lines += ["", "The single models picked different winners on "
                  + ", ".join(f"{folds[s][split][1]}/{len(folds[s][split][0][42])} games in {s}" for s in FOLDS)
                  + "."]
    lines += ["", "## Paired differences on opening games", "",
              "Each difference subtracts the named single model from the ensemble. The 95% bootstrap intervals "
              "resample matched games within each season and hold the two fitted checkpoints fixed.", "",
              "| Compared with | Openings | Accuracy change in percentage points (95% interval) | "
              "Log-loss change (95% interval) |", "| --- | --- | ---: | ---: |"]
    for seed in RUNS:
        for label, seasons in (("Earlier three", FOLDS[:-1]), (FOLDS[-1], FOLDS[-1:])):
            differences = [folds[s]["Opening"][0]["ensemble"] - folds[s]["Opening"][0][seed] for s in seasons]
            (acc, a, b), (loss, c, d) = paired_intervals(differences)
            lines.append(f"| Seed {seed} | {label} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) "
                         f"| {loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "Prepare the chronological folds, frozen ridge and seed 42 runs using the "
              "[original comparison](OPENING_FORWARD_RIDGE.md#reproduction).", "", "```sh",
              "export PYTHONPATH=project_demo:.",
              "for season in " + " ".join(FOLDS) + "; do",
              "  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model original --training-seed 142',
              "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_original_ensemble_report", "```"]
    return "\n".join(lines) + "\n"


def five_seed_report(folds):
    latest = FOLDS[-1]
    lines = [
        "# Five runs of the original ridge + co-play model", "",
        "The five runs used seeds 42, 142, 242, 342 and 442. The seeds and equal weights were fixed for this "
        "comparison. Each ensemble averages its members’ home-win probabilities for each game. Each run used "
        "the same training games, frozen ridge and chronological ridge offsets within each fold and retained "
        "its own checkpoint with the lowest predictive validation loss.", "",
        "## Winner prediction", "",
        "Each season cell gives correct picks, accuracy and log loss. The earlier mean weights the three prior "
        "openings equally. The final column covers the earlier validation window used to select checkpoints "
        "for the latest opening. The inputs include actual player minutes and court overlap from completed "
        "games. All four openings have been examined during project development.", "",
        "| Model | Earlier mean accuracy / loss | " + " | ".join(FOLDS) + " | Latest fold validation |",
        "| --- | ---: |" + " ---: |" * (len(FOLDS) + 1),
    ]
    models = {"ridge": "Ridge", **{s: f"Seed {s}" for s in FIVE_RUNS},
              "ensemble": "First two seeds", "five": "All five seeds"}
    for key, label in models.items():
        rows = [folds[s]["Opening"][0][key] for s in FOLDS]
        accuracy, loss = np.mean([arr.mean(axis=0) for arr in rows[:-1]], axis=0)
        cells = [*(cell(arr) for arr in rows), cell(folds[latest]["Validation"][0][key])]
        lines.append(f"| {label} | {accuracy:.2%} / {loss:.4f} | " + " | ".join(cells) + " |")
    lines += ["", "## Five seeds compared with two", "",
              "Differences subtract the two-seed ensemble. The paired 95% bootstrap intervals resample games "
              "within openings, keeping all fitted models fixed. A gain or loss is a game where the two "
              "ensembles picked different winners.", "",
              "| Opening | Correct picks gained / lost | Accuracy change in percentage points (95% interval) "
              "| Log-loss change (95% interval) |", "| --- | ---: | ---: | ---: |"]
    for label, seasons in (("Earlier three", FOLDS[:-1]), (latest, (latest,))):
        deltas = [folds[s]["Opening"][0]["five"] - folds[s]["Opening"][0]["ensemble"] for s in seasons]
        changed = np.concatenate(deltas)[:, 0]
        gained, lost = np.count_nonzero(changed > 0), np.count_nonzero(changed < 0)
        (acc, a, b), (loss, c, d) = paired_intervals(deltas)
        lines.append(f"| {label} | {gained} / {lost} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) "
                     f"| {loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "The [two-seed comparison](OPENING_ORIGINAL_ENSEMBLE.md#reproduction) gives the data preparation "
              "and training instructions for the first two members.", "", "```sh",
              "export PYTHONPATH=project_demo:.",
              "export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for season in " + " ".join(FOLDS) + "; do",
              "  for seed in 242 342 442; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --model original --policy forward --training-seed "$seed"',
              "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_original_ensemble_report --five-seeds",
              "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--five-seeds", action="store_true", help="Include seeds 242, 342 and 442")
    args = parser.parse_args()
    folds = {season: evaluate(season, FIVE_RUNS if args.five_seeds else RUNS) for season in FOLDS}
    if args.five_seeds:
        (HERE / "OPENING_FIVE_SEED_ENSEMBLE.md").write_text(five_seed_report(folds))
    else:
        (HERE / "OPENING_ORIGINAL_ENSEMBLE.md").write_text(report(folds))
