"""Summarize the matched profile-timing and rotation experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.whole_game_identity_ablation.report import SPLITS, _difference, _mean_sd, _summaries
from experiments.whole_game_training_seasons.pooling_report import check_alignment, load_predictions
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals, read_json
from model.common import write_json


CELLS = {
    "opening_projected": "Previous-season profiles, projected rotations",
    "opening_actual": "Previous-season profiles, actual rotations",
    "final_projected": "Same-season final profiles, projected rotations",
    "final_actual": "Same-season final profiles, actual rotations",
}
MODELS = {
    "ridge": "Ridge",
    "standalone": "Standalone co-play",
    "hybrid": "Frozen ridge + co-play",
}
EFFECTS = {
    "rotations_at_opening": ("Actual rotations with previous-season profiles", ("opening_actual",), ("opening_projected",)),
    "rotations_at_final": ("Actual rotations with same-season final profiles", ("final_actual",), ("final_projected",)),
    "profiles_at_projected": ("Same-season final profiles with projected rotations", ("final_projected",), ("opening_projected",)),
    "profiles_at_actual": ("Same-season final profiles with actual rotations", ("final_actual",), ("opening_actual",)),
    "both_changes": ("Both changes together", ("final_actual",), ("opening_projected",)),
    "interaction": ("Interaction between the two changes", ("final_actual", "opening_projected"),
                    ("final_projected", "opening_actual")),
}


def load_run(folder, seed, references):
    run, rows = {"seed": seed}, {}
    for split in SPLITS:
        per_model = {}
        for model in MODELS:
            context, logits = load_predictions(folder, split, model)
            match = references.setdefault(split, context)
            check_alignment(match, context, f"{folder}/{split}/{model}")
            winners = context[2] > 0
            loss = np.logaddexp(0., np.where(winners, -logits, logits))
            per_model[model] = np.column_stack(((logits > 0) == winners, loss))
        rows[split] = per_model
        run[split] = {model: dict(zip(METRICS, values.mean(axis=0).tolist()))
                      for model, values in per_model.items()}

    path = folder / "fit.json"
    if path.is_file():
        fit = read_json(path)
        if fit.get("seed", seed) != seed or fit.get("test_used_during_training", False):
            raise ValueError(f"Unexpected training configuration in {folder}")
        run["best_epochs"] = {model: info["best_epoch"] for model, info in fit.get("variants", {}).items()
                              if model in MODELS and "best_epoch" in info}
    return run, rows


def paired_effects(rows, game_ids):
    results = {}
    for key, (label, positive, negative) in EFFECTS.items():
        effects = {}
        for model in MODELS:
            change = sum(rows[cell][model] for cell in positive) - sum(rows[cell][model] for cell in negative)
            effects[model] = dict(difference=dict(zip(METRICS, change.mean(axis=0).tolist())),
                                  bootstrap=clustered_intervals(game_ids, change))
        results[key] = dict(label=label, positive=list(positive), negative=list(negative), models=effects)
    return results


def render_markdown(report):
    seeds = ", ".join(map(str, report["seeds"]))
    lines = [
        "# Co-play performance with matched games and inputs", "",
        f"All four conditions use the same chronological validation and test games and seeds {seeds}. "
        f"The test set contains {report['split_games']['test']:,} games.", "",
        "Profiles use the 507 features from the previous regular season or from the end of the same "
        "regular season. Projected rotations use earlier games. Actual rotations use the players and "
        "minutes observed in the game being scored. Only the previous-season profiles with projected "
        "rotations simulate a pregame forecast. The other three conditions measure how information "
        "available later affects performance. For a given profile date, the projected and actual "
        "rotation conditions share a scaler fitted on projected training rosters.", "",
        "| Inputs | Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for cell, models in report["summary"].items():
        for model, label in MODELS.items():
            dev, test = (models[split][model] for split in SPLITS)
            lines.append(f"| {CELLS[cell]} | {label} | {_mean_sd(dev['accuracy'], percent=True)} | "
                         f"{_mean_sd(dev['log_loss'])} | {_mean_sd(test['accuracy'], percent=True)} | "
                         f"{_mean_sd(test['log_loss'])} |")
    lines.extend([
        "", "The table averages seeds and shows their sample standard deviations.", "",
        "## Paired test effects", "",
        "Each input change is measured against the original input at the same setting of the other "
        "factor. The interaction measures how much the benefit of actual rotations changes when using "
        "same-season final profiles. Brackets show 95% intervals from resampling whole games, keeping "
        "each game’s predictions together across seeds and holding fitted models fixed.", "",
        "| Input change | Model | Accuracy change (pp) | Log-loss change |",
        "| --- | --- | ---: | ---: |",
    ])
    for effect in report["paired_test"].values():
        for model, estimate in effect["models"].items():
            lines.append(f"| {effect['label']} | {MODELS[model]} | {_difference(estimate, 'accuracy', 100, 2)} | "
                         f"{_difference(estimate, 'log_loss', 1, 4)} |")
    if "archive" in report:
        lines.extend([
            "", "## Comparison with the earlier saved models", "",
            "The archived experiments also varied in training coverage and profile preparation. "
            "The comparison pairs held-out predictions on common games within each seed.", "",
            "| Split | Model | Shared games | Earlier accuracy | Opening-night accuracy | Accuracy change (pp) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for protocol, models in report["archive"].items():
            for model, estimate in models.items():
                change = dict(difference=estimate["change"], bootstrap=estimate["paired"])
                lines.append(f"| {protocol.title()} | {MODELS[model]} | {estimate['unique_games']:,} | "
                             f"{estimate['earlier']['accuracy']:.2%} | {estimate['opening']['accuracy']:.2%} | "
                             f"{_difference(change, 'accuracy', 100, 2)} |")
    return "\n".join(lines) + "\n"


def write_report(output, cell_dirs, seeds):
    """Compare exactly matched archived predictions and write Markdown and JSON."""
    output, seeds = Path(output), tuple(seeds)
    if set(cell_dirs) != set(CELLS) or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Require all four input conditions and distinct seeds")
    references, runs, rows = {}, {}, {}
    for cell in CELLS:
        path = Path(cell_dirs[cell])
        cell_runs, cell_rows = zip(*(load_run(path / f"seed_{seed}", seed, references) for seed in seeds))
        runs[cell] = cell_runs
        rows[cell] = {
            model: np.concatenate([run["test"][model] for run in cell_rows]) for model in MODELS
        }
    if any(np.intersect1d(a, b).size for a, b in zip(references["dev"][:2], references["test"][:2])):
        raise ValueError("Validation and test games overlap")
    games = np.tile(references["test"][0], len(seeds))
    report = dict(seeds=seeds, split_games={split: len(ref[0]) for split, ref in references.items()},
                  cell_dirs={key: str(Path(path).resolve()) for key, path in cell_dirs.items()},
                  runs=runs, summary={cell: _summaries(cell_runs, MODELS) for cell, cell_runs in runs.items()},
                  paired_test=paired_effects(rows, games))
    archive = output / "archive_comparison.json"
    if archive.is_file():
        report["archive"] = read_json(archive)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", report)
    (output / "RESULTS.md").write_text(render_markdown(report))
    return report
