"""Compare time-ordered and shuffled ridge training on the same season openings."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.models.ridge import CORE_INPUTS
from ..whole_game_attention_comparison import read_partition, score
from ..whole_game_training_seasons.pooling_report import MARGIN_TOLERANCE
from ..whole_game_training_seasons.ridge_overlap_report import score_predictions
from .midseason_attention import measure
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_asof_report import MODELS, cell, reference_panel
from .opening_tanh_report import paired_intervals


HERE = Path(__file__).resolve().parent
ROOT = ASOF_ROOT.with_name("opening_forward_ridge")
PROTOCOLS = {
    "previous": "Previous shuffled, full attention training",
    "shuffled_matched": "Shuffled, matched attention training",
    "forward": "Chronological",
}


def evaluate(season):
    data_dir = ASOF_ROOT / season / "data"
    digest = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    panel = read_partition(data_dir, "test", ATTENTION_INPUTS)
    reference = reference_panel(season)
    np.testing.assert_array_equal(panel["game_id"], reference.game_id)
    np.testing.assert_array_equal(panel["margin"], reference.margin)
    truth = panel["home_win"].astype(bool)
    np.testing.assert_array_equal(truth, reference.margin > 0)
    ridge_dir = ROOT / season / "ridge"
    ridge_model = keras.saving.load_model(ridge_dir / "model.keras", compile=False)
    chronological_ridge = score(ridge_model, panel, CORE_INPUTS)
    final_weights = ridge_model.get_layer("frozen_ridge").get_weights()
    games = pd.read_parquet(data_dir / "games.parquet", columns=["partition", "row", "season", "game_id", "game_date"])
    train = games[games.partition.eq("train")].sort_values("row")
    validation = games[games.partition.eq("validation")]
    opening = games[games.partition.eq("test")].sort_values("row")
    np.testing.assert_array_equal(opening.game_date, reference.game_date)
    if (not games.game_id.is_unique or train.game_date.max() >= validation.game_date.min() or
            validation.game_date.max() >= opening.game_date.min()):
        raise ValueError(f"Overlapping train, validation or test dates in {season}")
    residual_games = train.loc[train.season.ne("2017-18")]
    residual_ids = sha256("\n".join(residual_games.game_id).encode()).hexdigest()
    details = {"train": len(train), "train_end": train.game_date.max(), "validation_end": validation.game_date.max(),
               "attention": len(residual_games), "new_scale": float(final_weights[2])}
    old_base = None
    scores = {}
    for policy in PROTOCOLS:
        folder = ASOF_ROOT / season if policy == "previous" else ROOT / season / policy
        outputs = {}
        models = {}
        for name in ("original", "tanh_q"):
            checkpoint = folder / name
            settings = json.loads((checkpoint / "result.json").read_text())
            if settings["training_seed"] != 42 or settings["data_manifest_sha256"] != digest:
                raise ValueError(f"Unexpected training settings in {checkpoint}")
            if policy != "previous":
                protocol = settings["protocol"]
                if (protocol["attention_game_ids_sha256"] != residual_ids or
                        protocol["attention_train_games"] != len(residual_games) or protocol["ridge_offsets"] != policy):
                    raise ValueError(f"Training rows or ridge offset method differ in {checkpoint}")
                if policy == "forward":
                    for field, file in (("forward_offsets_sha256", "offsets.parquet"), ("forward_model_sha256", "model.keras")):
                        if protocol[field] != sha256((ridge_dir / file).read_bytes()).hexdigest():
                            raise ValueError(f"Chronological ridge input differs in {checkpoint}")
            model = keras.saving.load_model(checkpoint / "model.keras", compile=False)
            models[name] = model
            coefficients, intercept, scale = model.get_layer("ridge").get_layer("frozen_ridge").get_weights()
            np.testing.assert_allclose(coefficients, final_weights[0], rtol=0, atol=1e-8)
            np.testing.assert_allclose(intercept, final_weights[1], rtol=0, atol=1e-8)
            if policy == "previous":
                details["old_scale"] = float(scale)
            if name == "tanh_q" and model.get_layer("coplay_backbone").variant != name:
                raise ValueError(f"Unexpected query projection in {checkpoint}")
            outputs[name] = score(model, panel, ATTENTION_INPUTS)
            result = outputs[name]
            np.testing.assert_allclose(result["total_logit"], result["base_logit"] + result["correction_logit"],
                                       rtol=0, atol=1e-9)
        base = outputs["original"]["base_logit"]
        np.testing.assert_allclose(outputs["tanh_q"]["base_logit"], base, rtol=0, atol=1e-9)
        if policy == "previous":
            old_base = base
        elif policy == "shuffled_matched":
            np.testing.assert_allclose(base, old_base, rtol=0, atol=1e-9)
        else:
            np.testing.assert_allclose(base, chronological_ridge["logit"], rtol=0, atol=1e-9)
            np.testing.assert_array_equal(base > 0, old_base > 0)
            val_panel = read_partition(data_dir, "validation", ATTENTION_INPUTS)
            np.testing.assert_array_equal(val_panel["game_id"], validation.sort_values("row").game_id)
            validation_scores = {"ridge": score(ridge_model, val_panel, CORE_INPUTS)["margin"]}
            opening_scores = {"ridge": chronological_ridge["margin"]}
            for name, model in models.items():
                validation_scores[name] = score(model, val_panel, ATTENTION_INPUTS)["total_logit"]
                opening_scores[name] = outputs[name]["total_logit"]
            details["near_miss"] = {}
            for name in MODELS:
                _, margins = score_predictions(validation_scores[name], val_panel["margin"],
                                               opening_scores[name], panel["margin"])
                details["near_miss"][name] = margins[:, 1].astype(bool)
            if season == FOLDS[-1]:
                details["attention_weights"] = measure(models, panel, pool_ensemble=False)
        outputs["ridge"] = {"logit": base}
        scores[policy] = {}
        for name in MODELS:
            logits, _, picks = outcome(outputs[name])
            if not np.isfinite(logits).all():
                raise ValueError(f"Nonfinite logits for {season}/{policy}/{name}")
            scores[policy][name] = np.column_stack((picks == truth, np.logaddexp(0., np.where(truth, -logits, logits))))
            if policy == "forward" and not details["near_miss"][name][picks == truth].all():
                raise ValueError("Near-miss accuracy must credit every correct winner pick")
    return scores, reference.game_date, details


def report(results, dates, details):
    history, current = FOLDS[:-1], FOLDS[-1]
    current_results = results[current]["forward"]
    best_loss = min(MODELS, key=lambda name: current_results[name][:, 1].mean())
    best_accuracy = max(MODELS, key=lambda name: current_results[name][:, 0].mean())
    lines = [
        "# Chronological ridge and co-play attention",
        "",
        f"Among the chronologically trained models, **{MODELS[best_accuracy]}** picked the most winners "
        f"({int(current_results[best_accuracy][:, 0].sum())} of {len(dates)}) from {dates.iloc[0]} through "
        f"{dates.iloc[-1]}. **{MODELS[best_loss]}** had the lowest log loss "
        f"({current_results[best_loss][:, 1].mean():.4f}).",
        "",
        "All three models use the same season-to-date player profiles, observed minutes and opening games. "
        "Both attention models also use observed court overlap. The historical mean weights the three "
        "earlier openings equally. Each season cell gives correct picks, accuracy and win log loss. "
        "[Dataset and previous models](OPENING_ASOF.md)",
        "",
        "## Winner prediction",
        "",
        "| Model | Training protocol | Historical mean accuracy / loss | " + " | ".join(FOLDS) + " |",
        "| --- | --- | ---: |" + " ---: |" * len(FOLDS),
    ]
    for name, label in MODELS.items():
        for policy, description in PROTOCOLS.items():
            if name == "ridge" and policy == "shuffled_matched":
                continue
            by_season = [results[s][policy][name] for s in FOLDS]
            acc, loss = np.mean([x.mean(axis=0) for x in by_season[:-1]], axis=0)
            lines.append(f"| {label} | {description} | {acc:.2%} / {loss:.4f} | "
                         + " | ".join(cell(x) for x in by_season) + " |")
    lines += [
        "", "## What changed during training", "",
        "The first training season, 2017–18, initializes ridge and its probability calibration. "
        "The first part fits a margin model and the second part supplies out-of-time margins with known outcomes. "
        "Five subsequent blocks contain whole calendar dates. Before predicting each block, ridge fits its "
        "feature preprocessing and margin coefficients using earlier games. Calibration uses previously "
        "scored margins and outcomes, then later blocks extend that history. For evaluation the final ridge "
        "uses all outer training games and a positive probability scale calibrated on out-of-time margins.",
        "",
        "The matched shuffled control trains the same two attention architectures on the same post-warm-up "
        "games and uses the previous randomized five-fold ridge offsets. The full shuffled control also "
        "includes the first season in attention training. Every architecture uses seed 42 and its earlier "
        "validation window for checkpoint selection. These openings have been used in earlier experiments.",
        "",
        "| Opening | Trained through | Validation ended | Final ridge training games | Matched attention training games | Shuffled probability scale | Chronological probability scale |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for season, d in details.items():
        lines.append(f"| {season} | {d['train_end']} | {d['validation_end']} | {d['train']:,} | "
                     f"{d['attention']:,} | {d['old_scale']:.5f} | {d['new_scale']:.5f} |")
    lines += [
        "",
        "The two final ridge fits have the same margin coefficients and intercept. The positive scale maps margin "
        "to home-win probability and preserves the sign of the pick. Changing ridge's fold procedure can therefore "
        "change standalone log loss and the fitted attention corrections while leaving standalone winner accuracy equal.",
        "", "## Paired differences", "",
        "Positive accuracy changes and negative loss changes favor the first model. Intervals use 4,000 "
        "paired game bootstrap samples within openings and condition on the fitted checkpoints.",
        "",
        "| Comparison | Openings | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |",
        "| --- | --- | ---: | ---: |",
    ]
    comparisons = [
        ("ridge", "previous", "ridge"),
        ("original", "shuffled_matched", "original"),
        ("tanh_q", "shuffled_matched", "tanh_q"),
        ("original", "forward", "ridge"),
        ("tanh_q", "forward", "ridge"),
        ("tanh_q", "forward", "original"),
    ]
    for name, other_policy, other_name in comparisons:
        contrast = f"{MODELS[name]} vs. {MODELS[other_name]} ({PROTOCOLS[other_policy].lower()})"
        for period, seasons in (("Earlier three", history), (current, (current,))):
            changes = [results[s]["forward"][name] - results[s][other_policy][other_name] for s in seasons]
            (acc, lo_a, hi_a), (loss, lo_l, hi_l) = paired_intervals(changes)
            lines.append(f"| {contrast} | {period} | {100*acc:+.2f} ({100*lo_a:+.2f}, {100*hi_a:+.2f}) "
                         f"| {loss:+.4f} ({lo_l:+.4f}, {hi_l:+.4f}) |")
    lines += [
        "", "## Accuracy with five-point near misses", "",
        f"Every correct winner counts. A wrong winner also counts if the predicted home-minus-away margin is "
        f"within {MARGIN_TOLERANCE} points of the actual margin. For example, predicting home by 2 when away "
        "wins by 3 qualifies. Each model uses a positive multiplier fitted on its earlier validation games "
        "to convert its score to points. The table uses the chronological fits. Counts in parentheses show "
        "correct picks plus credited near misses.", "",
        "| Model | Earlier three, mean | " + " | ".join(FOLDS) + " |",
        "| --- | ---: |" + " ---: |" * len(FOLDS),
    ]
    for name, label in MODELS.items():
        credited = [details[s]["near_miss"][name] for s in FOLDS]
        historical_mean = np.mean([games.mean() for games in credited[:-1]])
        cells = []
        for season, games in zip(FOLDS, credited, strict=True):
            correct = int(results[season]["forward"][name][:, 0].sum())
            misses = int(games.sum()) - correct
            cells.append(f"{games.mean():.2%} ({correct} + {misses})")
        lines.append(f"| {label} | {historical_mean:.2%} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Chronological models on the 2026–27 opening", "",
        "| Games | Dates | " + " | ".join(MODELS.values()) + " |", "| --- | --- | ---: | ---: | ---: |",
    ]
    for start in range(0, len(dates), 90):
        end = min(start + 90, len(dates))
        values = [cell(results[current]["forward"][m][start:end]) for m in MODELS]
        lines.append(f"| {start+1}–{end} | {dates.iloc[start]} to {dates.iloc[end-1]} | " + " | ".join(values) + " |")
    lines += ["", "## Teammate attention on the 2026–27 opening", "",
              "Each row summarizes the attention one player assigns to eligible teammates in one head. "
              "The averages include rows with at least two eligible players on both teams.", "",
              "| Model | Mean largest teammate weight | Rows with a weight above 99% |", "| --- | ---: | ---: |"]
    for name, stages in details[current]["attention_weights"].items():
        teammate = stages["teammate"]
        lines.append(f"| {MODELS[name]} | {teammate['mean_top_weight']:.2%} | {teammate['rows_over_99pct']:.2%} |")
    lines += ["", "## Reproduction", "", "Run from the repository root using the "
              "[season-to-date training environment](OPENING_ASOF.md#reproduction).", "", "```sh",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge",
              "for season in " + " ".join(FOLDS) + "; do",
              "  for policy in shuffled_matched forward; do",
              "    for model in original tanh_q; do",
              "      .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              "--season \"$season\" --policy \"$policy\" --model \"$model\"",
              "    done", "  done", "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge_report",
              "```"]
    return "\n".join(lines) + "\n"


def main():
    results, details = {}, {}
    for season in FOLDS:
        results[season], dates, details[season] = evaluate(season)
    (HERE / "OPENING_FORWARD_RIDGE.md").write_text(report(results, dates, details))


if __name__ == "__main__":
    main()
