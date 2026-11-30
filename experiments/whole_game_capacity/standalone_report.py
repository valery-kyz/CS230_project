"""Evaluate the preselected standalone capacity ensemble and its matched controls."""

import json
from hashlib import sha256

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, archived_predictions, read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_training_seasons.report import clustered_intervals
from . import model as capacity_model  # Register the saved Keras layer classes.
from .analyze import HERE, ROOT, game_metrics


SEEDS = (42, 43, 44)
SPLITS = ("validation", "test", "forward")
ARCHIVED = {"original": "coplay_attention", "hybrid": "ridge_coplay_attention"}
VARIANTS = {"replica": "0", "wider_heads": "2", "leaky_scorer": "7"}
ENSEMBLES = {"two_standard": ("original", "replica"), "primary": ("wider_heads", "leaky_scorer")}
NAMES = {
    "original": "Original standalone attention",
    "replica": "Standard architecture, second initialization",
    "wider_heads": "Four 16-channel heads",
    "leaky_scorer": "LeakyReLU scorer",
    "two_standard": "Average of two standard models",
    "primary": "Average of wider heads and LeakyReLU scorer",
    "hybrid": "Original ridge + attention",
}
METRICS = ["accuracy", "log_loss"]
ARTIFACTS = HERE / "artifacts/standalone"


def load_models(seed, run_dir):
    directories = {name: run_dir / model_id for name, model_id in ARCHIVED.items()}
    manifest_digest = sha256((run_dir.parent / "data/manifest.json").read_bytes()).hexdigest()
    for name, variant in VARIANTS.items():
        directory = ARTIFACTS / f"variant_{variant}/seed_{seed}"
        metadata = json.loads((directory / "result.json").read_text())
        training_seed = seed + 100 if name == "replica" else seed
        if (str(metadata["variant"]), metadata["split_seed"], metadata["training_seed"],
                metadata["data_manifest_sha256"]) != (variant, seed, training_seed, manifest_digest):
            raise ValueError(f"Fit metadata mismatch in {directory}")
        directories[name] = directory
    return {name: (keras.saving.load_model(directory / "model.keras", compile=False), directory)
            for name, directory in directories.items()}


def assess(models, split, data):
    wins = data["home_win"].astype(bool)
    games = pd.Index(data["game_id"], name="game_id")
    if not games.is_unique or games.hasnans:
        raise ValueError(f"Invalid game IDs on {split}")
    table = {}
    for name, (model, directory) in models.items():
        outputs = score(model, data, ATTENTION_INPUTS)
        if name != "hybrid" and set(outputs) != {"logit"}:
            raise ValueError(f"Expected a standalone logit from {name}")
        logits, probability, _ = outcome(outputs)
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits in {name} on {split}")
        if split == "validation" or (split == "test" and name in ARCHIVED):
            archived = archived_predictions(directory.parent, directory.name, split, data)
            np.testing.assert_allclose(probability, archived.home_win_probability, atol=1e-6, rtol=0)
        loss, accuracy = game_metrics(logits, wins)
        table[name] = pd.DataFrame(dict(accuracy=accuracy, log_loss=loss, probability=probability), index=games)
    for ensemble, (a, b) in ENSEMBLES.items():
        first, second = table[a], table[b]
        probability = (first.probability + second.probability) / 2
        # The likelihood of the observed winner is averaged for either label.
        loss = np.log(2.) - np.logaddexp(-first.log_loss, -second.log_loss)
        accuracy = ((probability > .5) == wins).astype(float)
        table[ensemble] = pd.DataFrame(dict(accuracy=accuracy, log_loss=loss, probability=probability), index=games)
    return table


def summarize(split_runs):
    combined = {name: pd.concat([tables[name] for tables in split_runs.values()]) for name in NAMES}
    result = {
        "predictions": len(combined["primary"]), "unique_games": combined["primary"].index.nunique(),
        "metrics": {name: rows[METRICS].mean().to_dict() for name, rows in combined.items()},
        "per_seed": {seed: {name: rows[METRICS].mean().to_dict() for name, rows in tables.items()}
                     for seed, tables in split_runs.items()},
        "primary_minus_control": {},
    }
    for challenger, control in (("primary", "original"), ("primary", "two_standard"), ("two_standard", "original")):
        differences = combined[challenger][METRICS] - combined[control][METRICS]
        intervals = clustered_intervals(differences.index, differences.to_numpy(), draws=4000)["intervals"]
        paired = {
            "difference": differences.mean().to_dict(), "paired_95pct_intervals": intervals,
            "wrong_to_correct": int((differences.accuracy > 0).sum()),
            "correct_to_wrong": int((differences.accuracy < 0).sum()),
        }
        if challenger == "primary":
            result["primary_minus_control"][control] = paired
        else:
            result["two_standard_minus_original"] = paired
    return result


def render(results):
    sets = results["sets"]
    lines = [
        "# Standalone attention with wider heads and a LeakyReLU scorer", "",
        "The primary candidate averages the home-win probabilities of two separately trained standalone models. "
        "One widens all four heads from 8 to 16 channels in both attention blocks. The other uses "
        "LeakyReLU with slope 0.01 in both hidden layers of the matchup scorer. Both retain "
        "32-dimensional player vectors. The probability average and its weights were chosen before these "
        "standalone fits using the earlier [ridge experiments](NEW_SPLITS.md).", "",
        "Each architecture uses the original game assignments, winner loss, and player profiles for seeds "
        "42–44. Validation log loss selects each checkpoint. An additional two-model control averages "
        "the original standalone model with the same architecture independently trained on the same games. "
        "Its second training seed equals the split seed plus 100. The ridge hybrid is included for context.", "",
        "| Model | Validation accuracy / log loss | Historical test accuracy / log loss | Later accuracy / log loss |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, name in NAMES.items():
        cells = []
        for split in SPLITS:
            metrics = sets[split]["metrics"][key]
            cells.append(f"{metrics['accuracy']:.2%} / {metrics['log_loss']:.4f}")
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += ["", "## Paired changes for the primary ensemble", "",
              "| Games | Comparison | Accuracy change in pp [95% interval] | Log-loss change [95% interval] |",
              "| --- | --- | ---: | ---: |"]
    for split, split_name in (("test", "Historical test"), ("forward", "Later season")):
        for control, row in sets[split]["primary_minus_control"].items():
            d = row["difference"]
            lo, hi = row["paired_95pct_intervals"]["accuracy"]
            llo, lhi = row["paired_95pct_intervals"]["log_loss"]
            lines.append(f"| {split_name} | {NAMES[control]} | {100*d['accuracy']:+.2f} "
                         f"[{100*lo:+.2f}, {100*hi:+.2f}] | {d['log_loss']:+.4f} [{llo:+.4f}, {lhi:+.4f}] |")
    lines += ["", "## Two standard models versus one", ""]
    for split, name in (("test", "Historical test"), ("forward", "Later-season")):
        paired = sets[split]["two_standard_minus_original"]
        lo, hi = paired["paired_95pct_intervals"]["log_loss"]
        a, b = paired["paired_95pct_intervals"]["accuracy"]
        lines.append(f"{name} log loss changed by {paired['difference']['log_loss']:+.4f} "
                     f"(95% interval {lo:+.4f} to {hi:+.4f}) and winner accuracy by "
                     f"{100*paired['difference']['accuracy']:+.2f} percentage points "
                     f"({100*a:+.2f} to {100*b:+.2f}).")
        lines.append("")
    lines += ["", f"Each split uses 582 validation and 590 historical test games. The three test splits contain "
              f"{sets['test']['unique_games']:,} distinct games. Each later-season fit scores the same 286 regular-season "
              "games played October 20–November 28, 2026. All sets use observed game rotations. The later panel "
              "uses prior-season player profiles and each fit’s frozen preprocessor. Both test panels have been "
              "used for earlier experiments. The 95% intervals use 4,000 game-level paired bootstrap draws, "
              "keeping repeated predictions for each game together and holding fitted checkpoints fixed. "
              "[Metrics by seed and paired winner counts](standalone.json)", "",
              "A secondary comparison averaged the probabilities from two ordinary models trained on "
              "identical inputs with batch sizes 64 and 128. "
              "[Batch-size comparison and checkpoint hashes](standalone_batch_blend.json)", "",
              "## Reproduce", "",
              "Run from the repository root with the original demo checkpoints and game data.", "",
              "```sh",
              "export PYTHONPATH=project_demo TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1",
              "export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for seed in 42 43 44; do",
              "  export TF_NUM_INTRAOP_THREADS=4",
              '  if [ "$seed" = 44 ]; then export TF_NUM_INTRAOP_THREADS=3; fi',
              "  for variant in 2 7 0; do",
              '    .venv/bin/python -m experiments.whole_game_capacity.standalone_fit --seed "$seed" --variant "$variant"',
              "  done",
              "done",
              "TF_NUM_INTRAOP_THREADS=4 .venv/bin/python -m experiments.whole_game_capacity.standalone_report",
              ".venv/bin/python -m experiments.whole_game_capacity.standalone_export",
              "```", ""]
    return "\n".join(lines)


def main():
    panel = load_panel()
    runs = {split: {} for split in SPLITS}
    for seed in SEEDS:
        reference = ROOT / REFERENCE / f"seed_{seed}"
        models = load_models(seed, reference / "run")
        seen = set()
        for split in SPLITS:
            if split == "forward":
                data, _ = build_panel(reference / "data", *panel)
            else:
                data = read_partition(reference / "data", split, ATTENTION_INPUTS)
            if seen.intersection(data["game_id"]):
                raise ValueError(f"Overlapping partitions on seed {seed}")
            seen.update(data["game_id"])
            runs[split][seed] = assess(models, split, data)
    results = {"seeds": SEEDS, "sets": {split: summarize(fits) for split, fits in runs.items()}}
    _write_json(HERE / "standalone.json", results)
    (HERE / "STANDALONE.md").write_text(render(results))


if __name__ == "__main__":
    main()
