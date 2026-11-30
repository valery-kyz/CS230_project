"""Compare date-available profiles and final profiles on three completed season openings."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .opening_asof_data import ROOT as ASOF_DATA
from .opening_asof_report import cell
from .opening_fold_data import FOLDS, GAME_INPUTS
from .opening_final_data import ROOT as FINAL_DATA, TIMING
from .opening_forward_ridge import ROOT as ASOF_FITS
from .opening_original_ensemble_report import FIVE_RUNS, evaluate
from .opening_tanh_learning_rate_report import evaluate_runs
from .opening_tanh_report import paired_intervals


FINAL_FITS = ASOF_FITS.with_name("opening_final_forward_ridge")
ARMS = {"As of game": (ASOF_DATA, ASOF_FITS), "Season end": (FINAL_DATA, FINAL_FITS)}
HEADLINES = {"ridge": "Ridge", 42: "Original, seed 42", "ensemble": "Two seeds", "five": "Five seeds"}
SINGLES = {seed: f"Seed {seed}" for seed in FIVE_RUNS if seed != 42}
EXTRAS = {
    "forward_qk_l2_0p0001/original": "Original, query/key L2 0.0001",
    "forward_attention_l2_0p01/original": "Original, attention probability L2 0.01",
    "forward_attention_l2_0p05/original": "Original, attention probability L2 0.05",
    "forward/key_mlp": "Two-layer ReLU key",
    "forward_qk_l2_0p0001/key_mlp": "Two-layer ReLU key, query/key L2 0.0001",
    "forward/tanh_q": "Two-layer query + tanh",
    "forward_qk_l2_0p0001/tanh_q": "Query + tanh, query/key L2 0.0001",
    "forward_attention_l2_0p05/tanh_q": "Query + tanh, attention probability L2 0.05",
    "forward_lr_0p0006/tanh_q": "Query + tanh, learning rate 0.0006",
    "forward_lr_0p0003/tanh_q": "Query + tanh, learning rate 0.0003",
    "forward_batch_32/tanh_q": "Query + tanh, batch 32",
    "forward_batch_128/tanh_q": "Query + tanh, batch 128",
    "forward_scorer_dropout_0p1/tanh_q": "Query + tanh, scorer dropout 0.10",
}
REPORT = Path(__file__).with_name("OPENING_SEASON_END.md")


def check_panels(season):
    left, right = [root / season / "data" for root, _ in ARMS.values()]
    roster_keys = ["game_id", "side", "slot", "player_id", "minutes", "weight"]
    for filename, cols, sort in (("games", None, ["game_id"]), ("rosters", roster_keys, roster_keys[:3])):
        frames = [pd.read_parquet(root / f"{filename}.parquet", columns=cols).sort_values(sort)
                  .reset_index(drop=True) for root in (left, right)]
        pd.testing.assert_frame_equal(*frames, check_dtype=False, check_exact=True)
    for split in ("train", "validation", "test"):
        with np.load(left / f"{split}.npz") as previous, np.load(right / f"{split}.npz") as final:
            for name in GAME_INPUTS:
                np.testing.assert_array_equal(previous[name], final[name], err_msg=f"{season}/{split}/{name}")
            for side in ("home", "away"):
                if np.array_equal(previous[side][:5], final[side][:5]):
                    raise ValueError(f"Expected a profile change in {season}/{split}/{side}")
    scopes = []
    for root, fits in ARMS.values():
        manifest = (root / season / "data/manifest.json").read_bytes()
        ridge = json.loads((fits / season / "ridge/result.json").read_text())
        if ridge["data_manifest_sha256"] != sha256(manifest).hexdigest():
            raise ValueError(f"Ridge data manifest mismatch in {fits}/{season}")
        config = json.loads(manifest)
        scopes.append((config["profile_timing"], config["feature_names"], config["roster_width"]))
    if [s[0] for s in scopes] != ["asof-missing", TIMING] or scopes[0][1:] != scopes[1][1:]:
        raise ValueError(f"Expected matching feature contracts and distinct profile timing in {season}")


def check_matched_runs(season):
    runs = {}
    for relative in [*(f"{folder}/original" for folder in FIVE_RUNS.values()), *EXTRAS]:
        comparable = []
        for _, fits in ARMS.values():
            settings = json.loads((fits / season / relative / "result.json").read_text())
            protocol = {k: v for k, v in settings["protocol"].items()
                        if k not in ("forward_offsets_sha256", "forward_model_sha256", "profile_timing")}
            comparable.append(([settings[k] for k in ("model", "training_seed", "epochs", "learning_rate",
                                                       "batch_size", "trainable_parameters")], protocol))
        if comparable[0] != comparable[1]:
            raise ValueError(f"Fit settings differ across profile arms in {season}/{relative}")
        if relative in EXTRAS or relative == "forward/original":
            runs[relative] = (relative, settings["learning_rate"], settings["batch_size"])
    return runs


def evaluate_fold(season):
    check_panels(season)
    runs = check_matched_runs(season)
    result = {}
    for label, (data_root, fits) in ARMS.items():
        main = evaluate(season, FIVE_RUNS, data_root=data_root, fit_root=fits)
        extras, _, _ = evaluate_runs(season, runs, data_root=data_root, fit_root=fits)
        np.testing.assert_allclose(extras.pop("forward/original"), main["Opening"][0][42], rtol=0, atol=1e-9)
        result[label] = {"opening": {**main["Opening"][0], **extras}, "validation": main["Validation"][0]}
    return result


def average(values):
    accuracy, loss = np.mean([v.mean(axis=0) for v in values], axis=0)
    return f"{accuracy:.2%} / {loss:.4f}"


def report(folds):
    labels = [*ARMS]
    coverage = {}
    for label, (root, _) in ARMS.items():
        rows = pd.concat([pd.read_parquet(root / season / "data/rosters.parquet", columns=["source", "minutes"],
                                         filters=[("partition", "==", "test")]) for season in FOLDS])
        available = rows.source.isin(["final", "prior"])
        coverage[label] = (int(available.sum()), len(rows), rows.loc[available, "minutes"].sum() / rows.minutes.sum())
    prior, final = [coverage[label] for label in labels]
    lines = [
        "# Final player statistics on three completed season openings", "",
        "The target is the winner of each completed game. The season-end arm uses the player's final "
        "statistics for the game's own season and phase throughout training, checkpoint validation and "
        "opening evaluation. Final statistics include information from the game being evaluated and from "
        "games played later. For example, the feature list includes season plus-minus and net rating. "
        "These results describe retrospective classification. The as-of-game arm uses the "
        "prior regular-season profile and its date-aware fallback.", "",
        f"Across the three openings, matching final profiles cover {final[0]:,}/{final[1]:,} player-game "
        f"appearances ({final[2]:.2%} of observed minutes). Immediately preceding regular-season profiles "
        f"cover {prior[0]:,}/{prior[1]:,} appearances ({prior[2]:.2%} of minutes). The as-of arm uses its "
        "older-profile or newcomer fallback for the rest. Individual columns can still require imputation.", "",
        "Both arms use identical chronological games, rosters, observed minutes and shared court time. "
        "Each arm fits its own ridge, forward-only training offsets, attention models and validation-selected "
        "checkpoints. Ensembles average home-win probabilities with equal weights. The two-run ensemble "
        "uses 42 and 142. The five-run ensemble adds 242, 342 and 442.", "",
        "All three season-opening samples have been examined in earlier experiments. The 2026–27 season "
        "is still in progress and has no final regular-season snapshot.", "",
        "## Main models", "",
        "Each opening cell gives correct winners, accuracy and binary log loss. The mean assigns equal "
        "weight to each season. Lower log loss favors more accurate probabilities.", "",
        "| Model | Profiles | Mean accuracy / loss | " + " | ".join(FOLDS) + " |",
        "| --- | --- | ---: |" + " ---: |" * len(FOLDS),
    ]
    for model, name in {**HEADLINES, **SINGLES}.items():
        for label in labels:
            values = [folds[s][label]["opening"][model] for s in FOLDS]
            lines.append(f"| {name} | {label} | {average(values)} | " + " | ".join(map(cell, values)) + " |")
    lines += ["", "## Paired differences", "",
              "Each cell subtracts the as-of result from the season-end result. Accuracy changes are in "
              "percentage points. The mean 95% intervals resample paired games within each season and "
              "hold the fitted checkpoints fixed.", "",
              "| Model | Mean accuracy change (95% interval) | Mean loss change (95% interval) | "
              + " | ".join(f"{s} accuracy / loss change" for s in FOLDS) + " |",
              "| --- | ---: | ---: |" + " ---: |" * len(FOLDS)]
    for model, name in HEADLINES.items():
        changes = [folds[s][labels[1]]["opening"][model] - folds[s][labels[0]]["opening"][model] for s in FOLDS]
        (acc, a, b), (loss, c, d) = paired_intervals(changes)
        cells = [f"{100 * v[:, 0].mean():+.2f} / {v[:, 1].mean():+.4f}" for v in changes]
        lines.append(f"| {name} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) | "
                     f"{loss:+.4f} ({c:+.4f}, {d:+.4f}) | " + " | ".join(cells) + " |")
    lines += ["", "## Benefit of attention within each profile policy", "",
              "| Profiles | Comparison | Mean accuracy change in points (95% interval) | "
              "Mean log-loss change (95% interval) |", "| --- | --- | ---: | ---: |"]
    for label in labels:
        for comparator in ("ridge", "ensemble"):
            changes = [folds[s][label]["opening"]["five"] - folds[s][label]["opening"][comparator] for s in FOLDS]
            (acc, a, b), (loss, c, d) = paired_intervals(changes)
            lines.append(f"| {label} | Five seeds versus {HEADLINES[comparator].lower()} | "
                         f"{100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) | "
                         f"{loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Additional training configurations", "",
              "All variants use seed 42. Defaults are Adam at 0.001, batch size 64, 25% scorer dropout "
              "and 10% attention dropout. The five original seeds appear above. Together the two tables "
              "cover 18 neural training configurations in each arm and season.", "",
              "| Model | Profiles | Mean accuracy / loss | " + " | ".join(FOLDS) + " |",
              "| --- | --- | ---: |" + " ---: |" * len(FOLDS)]
    for model, name in EXTRAS.items():
        for label in labels:
            values = [folds[s][label]["opening"][model] for s in FOLDS]
            lines.append(f"| {name} | {label} | {average(values)} | " + " | ".join(map(cell, values)) + " |")
    lines += ["", "## Validation windows", "",
              "These earlier games were used for checkpoint selection. Each column gives mean validation "
              "accuracy and log loss across the three folds.", "",
              "| Model | As of game | Season end |", "| --- | ---: | ---: |"]
    for model, name in HEADLINES.items():
        cells = [average([folds[s][label]["validation"][model] for s in FOLDS]) for label in labels]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "[Five-seed attention comparison](OPENING_SEASON_END_ATTENTION.md)", "",
              "## Reproduction", "",
              "Use the [original five-seed study](OPENING_FIVE_SEED_ENSEMBLE.md) and the matched "
              "forward-run training settings in the experiment archive. Run from the repository root.", "", "```sh",
              "export PYTHONPATH=project_demo:.",
              "export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_final_data",
              "for season in " + " ".join(FOLDS) + "; do",
              '  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge --season-final --season "$season"',
              "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_final_train --jobs 4",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_season_end_report",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_final_attention",
              "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    REPORT.write_text(report({s: evaluate_fold(s) for s in FOLDS}))
