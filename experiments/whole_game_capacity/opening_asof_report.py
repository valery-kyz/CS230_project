"""Score the main winner models under three policies for missing player profiles."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from .midseason_attention import measure
from .midseason_data import DATA as MIDSEASON_DATA
from .midseason_fallback_data import DATA as MIDSEASON_FALLBACK
from .opening_fallback_data import ROOT as FALLBACK_ROOT
from .opening_fold_data import FOLDS, ROOT as STRICT_ROOT
from .opening_asof_data import ROOT as ASOF_ROOT, PRIOR_GAMES, PRIOR_MINUTES
from .opening_tanh_report import paired_intervals
from .tanh_query_season_report import QUERY_DIR


CURRENT = "2026-27"
SEASONS = (*FOLDS, CURRENT)
POLICIES = {"strict": "Prior season only", "fallback": "Season-end fallback", "asof": "Season to date"}
MODELS = {"ridge": "Ridge", "original": "Original ridge + co-play", "tanh_q": "Two-layer query + tanh"}


def score_policy(season, policy, reference, forward):
    folders = {"strict": STRICT_ROOT, "fallback": FALLBACK_ROOT, "asof": ASOF_ROOT}
    root = folders[policy] / season
    data_dir = root / "data"
    if season == CURRENT and policy != "asof":
        data_dir = MIDSEASON_DATA if policy == "strict" else MIDSEASON_FALLBACK
        root = data_dir.parent
        data, _ = build_panel(data_dir, *forward)
    else:
        data = read_partition(data_dir, "test", ATTENTION_INPUTS)
        index = pd.read_parquet(data_dir / "games.parquet", filters=[("partition", "=", "test")]).sort_values("row")
        np.testing.assert_array_equal(index.game_id, reference.game_id)
        np.testing.assert_array_equal(index.game_date, reference.game_date)
    np.testing.assert_array_equal(data["game_id"], reference.game_id)
    np.testing.assert_array_equal(data["margin"], reference.margin)
    truth = data["home_win"].astype(bool)
    np.testing.assert_array_equal(truth, reference.margin.to_numpy() > 0)

    directories = {"original": root / "original", "tanh_q": root / "tanh_q"}
    if season == CURRENT and policy == "strict":
        directories = {"original": root / "hybrid_42", "tanh_q": QUERY_DIR}
    digest = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    outputs, nets = {}, {}
    for model, directory in directories.items():
        settings = json.loads((directory / "result.json").read_text())
        if (settings["model"], settings["training_seed"], settings["data_manifest_sha256"]) != (directory.name, 42, digest):
            raise ValueError(f"Unexpected fit or preprocessing in {directory}")
        net = keras.saving.load_model(directory / "model.keras", compile=False)
        if model == "tanh_q" and net.get_layer("coplay_backbone").variant != "tanh_q":
            raise ValueError(f"Unexpected teammate projection in {directory}")
        nets[model] = net
        outputs[model] = score(net, data, ATTENTION_INPUTS)
        result = outputs[model]
        np.testing.assert_allclose(result["total_logit"], result["base_logit"] + result["correction_logit"],
                                   rtol=0, atol=1e-9)
    base = outputs["original"]["base_logit"]
    np.testing.assert_allclose(outputs["tanh_q"]["base_logit"], base, rtol=0, atol=1e-9)
    outputs["ridge"] = {"logit": base}
    measures = {}
    for model, result in outputs.items():
        logits, _, pick = outcome(result)
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite predictions for {season}/{policy}/{model}")
        measures[model] = np.column_stack((pick == truth, np.logaddexp(0., np.where(truth, -logits, logits))))
    attention = measure(nets, data, pool_ensemble=False) if (season, policy) == (CURRENT, "asof") else None
    return measures, attention


def reference_panel(season):
    if season == CURRENT:
        frame = pd.read_parquet(MIDSEASON_DATA.parent / "predictions-forward.parquet").rename(
            columns={"actual_margin": "margin"})
    else:
        frame = pd.read_parquet(STRICT_ROOT / season / "data/games.parquet", filters=[("partition", "=", "test")])
        frame["margin"] = frame.home_points - frame.away_points
    if frame.game_id.duplicated().any():
        raise ValueError(f"Duplicate game IDs in {season}")
    return frame.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def cell(metrics):
    acc, loss = metrics.mean(axis=0)
    return f"{int(metrics[:, 0].sum())}/{len(metrics)} ({acc:.2%}) / {loss:.4f}"


def render(all_scores, dates, attention):
    history_loss = {m: np.mean([all_scores[s]["asof"][m][:, 1].mean() for s in FOLDS]) for m in MODELS}
    earlier_best = min(history_loss, key=history_loss.get)
    latest = all_scores[CURRENT]["asof"]
    current_best = min(MODELS, key=lambda m: latest[m][:, 1].mean())
    sources = json.loads((ASOF_ROOT / CURRENT / "data/manifest.json").read_text())["partitions"]["test"]["sources"]
    older, newcomers = sources["older"], sources["newcomer"]
    missing_count = older["appearances"] + newcomers["appearances"]
    earlier_games = older["with_recorded_prior_days"] + newcomers["with_recorded_prior_days"]
    minute_share = (older["minutes"] + newcomers["minutes"]) / sum(s["minutes"] for s in sources.values())
    lines = ["# Using earlier games to fill missing player profiles", "",
             f"With season-to-date profiles, **{MODELS[earlier_best]}** had the lowest mean log loss across "
             f"the three earlier season openings ({history_loss[earlier_best]:.4f}). On the 2026–27 opening, "
             f"**{MODELS[current_best]}** had the lowest log loss ({latest[current_best][:, 1].mean():.4f}) "
             f"and picked {int(latest[current_best][:, 0].sum())} of {len(dates)} winners.", "",
             "The three models estimate winners using observed minutes. The hybrids also use observed teammate and "
             "opponent court overlap. All three profile policies use the same expanding-window game splits. Both "
             "hybrids train with seed 42, share the same ridge offset within a fold and policy, and select a "
             "checkpoint by log loss on a validation period before the season opening.", "",
             "Prior season only uses a player's previous regular-season profile when available and a missing-profile "
             "vector otherwise. Season-end fallback fills absent profiles in training and validation with each "
             "player’s eventual final profile for the season and phase. It uses only prior-season profiles on the "
             "opening tests. Season to date applies the same missing-profile rule during training, validation "
             "and evaluation, using only games on earlier calendar dates.", "",
             "With season-to-date profiles, players missing last year's profile start from their most recent "
             "older NBA regular-season profile if available. Otherwise their starting minutes and scoring rates "
             "come from earlier training appearances of players with no archived season profile. The model "
             "updates games played, minutes per game and points per game from that player’s earlier games "
             f"that season. The starting minutes per game carry the weight of {PRIOR_GAMES:g} appearances, and "
             f"the starting points per minute carry the weight of {PRIOR_MINUTES:g} minutes. Other unavailable "
             "features use training-fold imputation. The immediately preceding-season availability flag and the "
             "fraction of missing source fields describe profile coverage. All policies have 507 features per player. "
             "[Feature construction](opening_asof_data.py)", "",
             f"On the {CURRENT} opening panel, {missing_count} player-game appearances used the fallback "
             f"({minute_share:.2%} of minutes). Of these, {older['appearances']} had an older season profile, "
             f"and {earlier_games} had personal box scores from at least one earlier date that season. "
             "Each profile policy includes its own refit of the model.", "",
             "## Accuracy and win log loss", "",
             "Each opening cell gives wins picked correctly, accuracy and win log loss. Lower log loss is better. "
             "The historical mean weights the three earlier openings equally. The 2026–27 opening ends November 28. "
             "These historical and 2026–27 games previously informed project experiments.", "",
             "| Model | Profile policy | 2023–26 mean accuracy / loss | " + " | ".join(SEASONS) + " |",
             "| --- | --- | ---: |" + " ---: |" * len(SEASONS)]
    for model, name in MODELS.items():
        for policy, label in POLICIES.items():
            folds = [all_scores[season][policy][model] for season in SEASONS]
            acc, loss = np.mean([fold.mean(axis=0) for fold in folds[:-1]], axis=0)
            lines.append(f"| {name} | {label} | {acc:.2%} / {loss:.4f} | " + " | ".join(map(cell, folds)) + " |")
    lines += ["", "## Paired differences", "",
              "Positive accuracy changes and negative log-loss changes favor the first model. The 95% intervals "
              "use 4,000 paired bootstrap draws of games within each opening and condition on the fitted checkpoints. "
              "Each earlier opening has equal weight.", "",
              "| Comparison | Opening | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |",
              "| --- | --- | ---: | ---: |"]
    for model, baseline_policy, baseline_model in (
            ("ridge", "fallback", "ridge"), ("original", "fallback", "original"), ("tanh_q", "fallback", "tanh_q"),
            ("original", "asof", "ridge"), ("tanh_q", "asof", "ridge"), ("tanh_q", "asof", "original")):
        if baseline_policy == "fallback":
            label = MODELS[model] + ", season to date minus season-end fallback"
        else:
            label = f"{MODELS[model]} minus {MODELS[baseline_model]}, both season to date"
        for period, group in (("Earlier three", FOLDS), (CURRENT, [CURRENT])):
            changes = [all_scores[s]["asof"][model] - all_scores[s][baseline_policy][baseline_model] for s in group]
            (acc, a, b), (loss, c, d) = paired_intervals(changes)
            lines.append(f"| {label} | {period} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) | "
                         f"{loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## 2026–27 season-to-date profiles by game block", "",
              "Games are ordered by date and game ID. The final block contains the remaining 16 games.", "",
              "| Games | Dates | " + " | ".join(MODELS.values()) + " |", "| --- | --- | ---: | ---: | ---: |"]
    for start in range(0, len(dates), 90):
        end = min(start + 90, len(dates))
        cells = [cell(all_scores[CURRENT]["asof"][m][start:end]) for m in MODELS]
        lines.append(f"| {start + 1}–{end} | {dates.iloc[start]} to {dates.iloc[end - 1]} | " + " | ".join(cells) + " |")
    lines += ["", "## 2026–27 teammate attention", "",
              "Rows include both teams and require at least two eligible players. Each head is measured separately "
              "before averaging over player–head rows.", "",
              "| Season-to-date model | Mean largest teammate weight | Rows above 99% |",
              "| --- | ---: | ---: |"]
    for model, stages in attention.items():
        teammate = stages["teammate"]
        lines.append(f"| {MODELS[model]} | {teammate['mean_top_weight']:.2%} | {teammate['rows_over_99pct']:.2%} |")
    lines += ["", "## Reproduction", "",
              "Use the project environment and prepared controls in the "
              "[historical](OPENING_FOLDS.md) and [2026–27](MIDSEASON_FALLBACK.md) comparisons.", "",
              "```sh",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_fallback_data",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_asof_data",
              "for season in " + " ".join(SEASONS) + "; do",
              "  for model in original tanh_q; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season \"$season\" "
              "--model \"$model\" --training-profiles asof",
              "    if [ \"$season\" != 2026-27 ]; then",
              "      .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season \"$season\" "
              "--model \"$model\" --training-profiles opening-fill",
              "    fi", "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_asof_report", "```", ""]
    return "\n".join(lines)


def main():
    forward = load_panel()
    panels = {season: reference_panel(season) for season in SEASONS}
    scores = {}
    current_attention = None
    for season, panel in panels.items():
        scores[season] = {}
        for policy in POLICIES:
            scores[season][policy], attention = score_policy(season, policy, panel, forward)
            if attention is not None:
                current_attention = attention
    text = render(scores, panels[CURRENT].game_date, current_attention)
    Path(__file__).with_name("OPENING_ASOF.md").write_text(text)


if __name__ == "__main__":
    main()
