"""Rank completed-game predictors on equally weighted historical season openings."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import read_partition, score
from . import teammate_projection_model  # Register the trained custom layers.
from .midseason_attention import measure
from .opening_fold_data import FOLDS, ROOT


HERE = Path(__file__).resolve().parent
HYBRIDS = ("original", "key_mlp", "key_value_mlp", "qk_tanh")
MEMBERS = ("standalone_42", "standalone_142")
LABELS = {"ridge": "Ridge alone", "original": "Original ridge + co-play", "key_mlp": "Two-layer key",
          "key_value_mlp": "Two-layer key and value", "qk_tanh": "Tanh query and key",
          "standalone_42": "Standalone co-play", "ensemble": "Two-member standalone ensemble"}


def evaluate_fold(season):
    fold = ROOT / season
    data_dir = fold / "data"
    manifest_hash = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    data = read_partition(data_dir, "test", ATTENTION_INPUTS)
    games = pd.read_parquet(data_dir / "games.parquet").query("partition == 'test'").sort_values("row")
    ids = pd.Index(data["game_id"], name="game_id")
    truth = data["home_win"].astype(bool)
    np.testing.assert_array_equal(games.game_id, ids)
    np.testing.assert_array_equal(games.home_points > games.away_points, truth)
    if not ids.is_unique or set(games.season) != {season} or set(games.season_type) != {"Regular Season"}:
        raise ValueError(f"Unexpected opening games for {season}")
    models, epochs = {}, {}
    for arm in (*HYBRIDS, *MEMBERS):
        result = json.loads((fold / arm / "result.json").read_text())
        if result["data_manifest_sha256"] != manifest_hash or result["model"] != arm:
            raise ValueError(f"Unexpected checkpoint in {fold / arm}")
        models[arm] = keras.saving.load_model(fold / arm / "model.keras", compile=False)
        epochs[arm] = result["selected_epoch"]

    logits = {arm: score(model, data, ATTENTION_INPUTS) for arm, model in models.items()}
    base = logits["original"]["base_logit"]
    for arm in HYBRIDS:
        np.testing.assert_allclose(logits[arm]["base_logit"], base, rtol=0, atol=1e-9)
        np.testing.assert_allclose(logits[arm]["total_logit"], base + logits[arm]["correction_logit"], rtol=0, atol=1e-9)
    logits["ridge"] = {"logit": base}
    probabilities, losses = {}, {}
    for arm, scores in logits.items():
        decision, probabilities[arm], _ = outcome(scores)
        losses[arm] = np.logaddexp(0, np.where(truth, -decision, decision))
    first, second = MEMBERS
    probabilities["ensemble"] = (probabilities[first] + probabilities[second]) / 2
    losses["ensemble"] = np.log(2) - np.logaddexp(-losses[first], -losses[second])

    sharp = measure({arm: models[arm] for arm in HYBRIDS}, data, pool_ensemble=False)
    standalone = measure({"standalone": models[first], "replica": models[second]}, data)
    sharp.update(standalone_42=standalone["standalone"], ensemble=standalone["ensemble"])
    scored = pd.DataFrame({arm: losses[arm] for arm in LABELS}, index=ids)
    if not np.isfinite(scored.to_numpy()).all():
        raise ValueError(f"Nonfinite opening-game loss in {season}")
    correct = {arm: int(np.count_nonzero((probabilities[arm] > .5) == truth)) for arm in LABELS}
    return scored, correct, sharp, epochs


def compare(folds):
    fold_loss = pd.DataFrame({s: f[0].mean() for s, f in folds.items()}).T
    # Each draw resamples games within each opening, retaining the original equal season weights.
    rng = np.random.default_rng(42)
    draws = np.zeros((4000, len(LABELS)))
    for scored, *_ in folds.values():
        diff = scored.subtract(scored.original, axis="index").to_numpy()
        indices = rng.integers(len(scored), size=(len(draws), len(scored)))
        draws += diff[indices].mean(axis=1) / len(folds)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    ranks = pd.DataFrame({"mean": fold_loss.mean(), "low": lo, "high": hi}, index=list(LABELS))
    return ranks.sort_values("mean", kind="stable")


def lock_selection(ranks, folds):
    winner = str(ranks.index[0])
    midseason = HERE / "artifacts/chronological_midseason_2026_27"
    if winner in ("ridge", "original"):
        models = [midseason / "hybrid_42"]
    elif winner in HYBRIDS:
        models = [HERE / "artifacts/teammate_projections/chronological_42" / winner]
    else:
        models = [midseason / member for member in (MEMBERS if winner == "ensemble" else [winner])]
    paths = [model / "model.keras" for model in models]
    paths.extend(midseason / "data" / name for name in ("preprocessing.json", "manifest.json"))
    record = {
        "architecture": winner, "name": LABELS[winner], "criterion": "minimum equal-season mean opening win log loss",
        "mean_log_loss": ranks["mean"].to_dict(),
        "opening_games": {s: {"count": len(f[0]), "ordered_game_ids_sha256":
                              sha256("\n".join(map(str, f[0].index)).encode()).hexdigest()} for s, f in folds.items()},
        "files_relative_to_experiment": {str(p.relative_to(HERE)): sha256(p.read_bytes()).hexdigest() for p in paths},
        "decision": ("base_logit" if winner == "ridge" else "total_logit" if winner in HYBRIDS
                     else "average member home-win probabilities" if winner == "ensemble" else "logit"),
        "confirmation": {"season": "2026-27", "season_type": "Regular Season", "start_inclusive": "2026-11-29",
                         "whole_dates_until_at_least_games": 280, "eligibility": "same completed-game filter as the historical folds",
                         "profiles": "previous regular season", "minutes_and_overlaps": "observed"},
    }
    path = ROOT / "selection.json"
    # Link the complete file into place once, including when multiple reports run concurrently.
    with NamedTemporaryFile(dir=ROOT, mode="w", encoding="utf-8") as temp:
        json.dump(record, temp, indent=2, allow_nan=False)
        temp.write("\n")
        temp.flush()
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if json.loads(path.read_text()) != record:
                raise ValueError(f"Selection record differs from the existing lock at {path}")
    return record


def markdown(folds, ranks, protocols, selection):
    winner = selection["architecture"]
    lines = ["# Expanding-window comparison across three NBA season openings", "",
             f"**{LABELS[winner]}** ranked first at **{ranks.loc[winner, 'mean']:.4f}** mean opening log loss. "
             "Each season receives one third of the weight. The opening games determine architecture selection. "
             "An earlier validation window in each fold determines the training epoch.", "",
             "| Season opening | Training range and games | Early-stopping range and games | Opening range and games |",
             "| --- | --- | --- | --- |"]
    for season, info in protocols.items():
        cells = [f"{p['first_date']} to {p['last_date']} ({p['count']:,})" for p in (info[k] for k in ("train", "validation", "test"))]
        lines.append(f"| {season} | " + " | ".join(cells) + " |")
    lines += ["", "The two preceding-season cutoffs use whole dates reaching 50% and 75% of eligible games. "
              "The opening includes all eligible regular-season games through the first date reaching 280. "
              "Each fold fits preprocessing and ridge on its training games. Ridge uses randomized five-fold "
              "out-of-fold training scores for the hybrid corrections. Every model uses previous-season player profiles "
              "and observed minutes. Attention models also use observed court overlap.", "",
              "## Opening-game performance", "",
              "Models are ordered by the unrounded mean log loss. Each season cell shows correct picks and log loss. "
              "Mean accuracy weights seasons equally. Paired 95% intervals compare mean log loss with the original hybrid "
              "by resampling games within each opening 4,000 times. They condition on these three seasons and fitted checkpoints.", "",
              "| Model | Mean log loss | Mean accuracy | " + " | ".join(folds) + " | Change vs. original (95% interval) |",
              "| --- | ---: | ---: |" + " ---: |" * (len(folds) + 1)]
    for arm, ranking in ranks.iterrows():
        cells = [f"{cnt[arm]}/{len(scores)} · {scores[arm].mean():.4f}" for scores, cnt, *_ in folds.values()]
        accuracy = np.mean([cnt[arm] / len(scores) for scores, cnt, *_ in folds.values()])
        change = ranking["mean"] - ranks.loc["original", "mean"]
        interval = "reference" if arm == "original" else f"{change:+.4f} ({ranking.low:+.4f}, {ranking.high:+.4f})"
        lines.append(f"| {LABELS[arm]} | {ranking['mean']:.4f} | {accuracy:.2%} | " + " | ".join(cells) + f" | {interval} |")
    lines += ["", "## Attention concentration", "",
              "Each cell gives the mean largest weight and the percentage of player–head rows giving one player over 99%. "
              "Rows require at least two eligible keys. The ensemble pools both members’ heads and averages their game probabilities.", "",
              "| Model | Stage | " + " | ".join(folds) + " |", "| --- | --- |" + " ---: |" * len(folds)]
    for arm in ranks.index.drop("ridge"):
        for stage in ("teammate", "opponent"):
            stats = [f[2][arm][stage] for f in folds.values()]
            cells = [f"{x['mean_top_weight']:.2%} / {x['rows_over_99pct']:.2%}" for x in stats]
            lines.append(f"| {LABELS[arm]} | {stage.title()} | " + " | ".join(cells) + " |")
    lines += ["", "## Checkpoint selection", "", "Hybrids and the single standalone model use seed 42. "
              "The ensemble averages the standalone model with a second fit using seed 142. Each fit selected its own epoch "
              "by early-stopping-window log loss.", "", "| Checkpoint | " + " | ".join(folds) + " |",
              "| --- |" + " ---: |" * len(folds)]
    for arm in (*HYBRIDS, *MEMBERS):
        label = LABELS.get(arm, "Standalone replica (seed 142)")
        lines.append(f"| {label} | " + " | ".join(str(f[3][arm]) for f in folds.values()) + " |")
    lines += ["", "## Prospective confirmation", "",
              "The ranking uses these three historical openings exclusively. Some historical games also appeared "
              "in earlier shuffled experiments. The confirmation block begins on "
              "November 29, 2026 and closes on the first whole date with at least 280 eligible completed games. "
              "The selection record pins the matching checkpoint trained through January 22, 2026 and its preprocessing. "
              "Confirmation is pending. [Selection record](artifacts/opening_folds/selection.json)", "",
              "## Reproduction", "", "Run from the repository root with the environment in [the chronological protocol](MIDSEASON.md).",
              "", "```sh", ".venv/bin/python -m experiments.whole_game_capacity.opening_fold_data",
              "for season in " + " ".join(FOLDS) + "; do", "  for model in " + " ".join((*HYBRIDS, *MEMBERS)) + "; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season \"$season\" --model \"$model\"",
              "  done", "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_fold_report",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_fold_confirm", "```", ""]
    return "\n".join(lines)


def main():
    folds, protocols = {}, {}
    for season in FOLDS:
        print(f"Evaluating {season}", flush=True)
        folds[season] = evaluate_fold(season)
        protocols[season] = json.loads((ROOT / season / "protocol.json").read_text())
        if len(folds[season][0]) != protocols[season]["test"]["count"]:
            raise ValueError(f"Opening cohort size differs from the protocol for {season}")
    all_ids = np.concatenate([f[0].index for f in folds.values()])
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Opening-game assessments overlap across folds")
    ranks = compare(folds)
    selection = lock_selection(ranks, folds)
    (HERE / "OPENING_FOLDS.md").write_text(markdown(folds, ranks, protocols, selection))


if __name__ == "__main__":
    main()
