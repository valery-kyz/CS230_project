"""Compare original-model heads on matched games under as-of and final profile timing."""

from itertools import combinations
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from ..whole_game_attention_comparison import read_partition
from ..whole_game_assist_head.assists import head_scores, masks, score_recipients
from ..whole_game_assist_head.labels import TARGETS, dense_labels
from .basketball_head_traits import match
from .midseason_attention import measure
from .opening_final_train import BASE, FINAL, REFERENCE, SEASONS
from .opening_five_seed_attention import SEEDS
from .opening_season_end_report import EXTRAS


ARMS = {"As-of": ("opening_asof", REFERENCE), "Final": ("opening_final", FINAL)}
STAGES = ("teammate", "opponent")
TRAITS = ("base_p100_PTS", "base_p100_AST", "base_p100_REB", "base_p100_FG3A",
          "advanced_USG_PCT", "base_pg_MIN", "POSITION_C")


def observed_rows(panel, stage, side):
    other = "away" if side == "home" else "home"
    target = side if stage == "teammate" else other
    seconds = panel[f"{side}_coplay"] if stage == "teammate" else panel["cross_coplay"]
    if stage == "opponent" and side == "away":
        seconds = seconds.swapaxes(1, 2)
    mask = (seconds > 0) & (panel[f"{side}_weights"] > 0)[:, :, None] & (panel[f"{target}_weights"] > 0)[:, None, :]
    return target, seconds, mask


def attention_rows(model, panel):
    parts = {(s, t): [] for s in STAGES for t in ("home", "away")}
    for start in range(0, len(panel["game_id"]), 64):
        batch = {k: panel[k][start:start + 64] for k in ATTENTION_INPUTS}
        output = inspect_attention(model, batch)
        for (stage, side), chunks in parts.items():
            _, _, mask = observed_rows(batch, stage, side)
            details = output[f"{side}_{stage}"]
            np.testing.assert_array_equal(mask, details["pair_mask"])
            weights = np.asarray(details["attention_weights"]).swapaxes(1, 2)[mask.sum(-1) >= 2]
            np.testing.assert_allclose(weights.sum(-1), 1., atol=1e-6, rtol=0)
            chunks.append(weights)
    return {s: np.concatenate(parts[s, "home"] + parts[s, "away"]) for s in STAGES}


def player_traits(panel, state, stage):
    """Score both arms' selections using exactly the same final-profile basketball descriptors."""
    indices = [state["feature_names"].index(k) for k in TRAITS]
    units = np.asarray(state["scales"])[indices] * [1, 1, 1, 1, 100, 1, 100]
    shares, traits = [], []
    for side in ("home", "away"):
        target, seconds, mask = observed_rows(panel, stage, side)
        selected = mask.sum(-1) >= 2
        game, _ = np.where(selected)
        sec = np.where(mask, seconds, 0)[selected].astype(np.float64)
        shares.append(sec / sec.sum(-1, keepdims=True))
        # Centers cancel in a difference of two row-weighted means.
        traits.append(panel[target][:, :, indices][game] * units)
    return np.concatenate(shares), np.concatenate(traits)


def calculate(season):
    panels = {}
    for arm, (source, _) in ARMS.items():
        data = BASE / source / season / "data"
        panels[arm] = {split: read_partition(data, split, ATTENTION_INPUTS) for split in ("validation", "test")}
    for split in ("validation", "test"):
        for name, values in panels["As-of"][split].items():
            if name not in ("home", "away"):
                np.testing.assert_array_equal(values, panels["Final"][split][name])
    validation, opening = {}, {}
    latest = season == SEASONS[-1]
    if latest:
        data = BASE / ARMS["Final"][0] / season / "data"
        test = panels["Final"]["test"]
        roster = pd.read_parquet(data / "rosters.parquet")
        counts = dense_labels(test, roster, pd.read_parquet(TARGETS / "pairs.parquet"))
        seconds, _, nonself = masks(test)
        time_scores = np.log(np.where(nonself, seconds, 1.).astype(float))
        shared_time = score_recipients(time_scores, nonself, counts)["top1"]
        state = json.loads((data / "preprocessing.json").read_text())
    recipient_rates = {}
    for arm, (_, root) in ARMS.items():
        for seed in SEEDS:
            run = "forward" if seed == 42 else f"forward_seed_{seed}"
            path = root / season / run / "original"
            model = keras.saving.load_model(path / "model.keras", compile=False)
            validation[arm, seed] = {s: w.argmax(-1) for s, w in attention_rows(model, panels[arm]["validation"]).items()}
            opening[arm, seed] = attention_rows(model, panels[arm]["test"])
            if latest:
                scores = head_scores(model, panels[arm]["test"])
                recipient_rates[arm, seed] = [score_recipients(scores[:, :, h], nonself, counts)["top1"] for h in range(4)]
    stats, roles = {}, {}
    for stage in STAGES:
        if latest:
            shares, traits = player_traits(panels["Final"]["test"], state, stage)
        for arm in ARMS:
            heads = [opening[arm, s][stage] for s in SEEDS]
            peaks = np.array([h.max(-1).mean(dtype=np.float64) for h in heads])
            picks = {s: opening[arm, s][stage].argmax(-1) for s in SEEDS}
            agreements = []
            for a, b in combinations(SEEDS, 2):
                order = match(validation[arm, a][stage], validation[arm, b][stage])
                agreements.append((picks[a] == picks[b][:, order]).mean())
            stats[arm, stage] = (len(heads[0]), peaks.mean(), np.mean(agreements))
            if latest:
                # A single reference in both arms makes the two per-head tables comparable.
                aligned = []
                for seed in SEEDS:
                    order = match(validation["As-of", 42][stage], validation[arm, seed][stage])
                    delta = opening[arm, seed][stage][:, order, :] - shares[:, None, :]
                    aligned.append(np.einsum("rhk,rkf->hf", delta, traits, optimize=True) / len(delta))
                roles[arm, stage] = np.median(aligned, axis=0)
    return stats, roles, (recipient_rates, shared_time, int(counts.sum())) if latest else None


def variant_concentration():
    runs = {"forward/original": "Original, seed 42", **EXTRAS}
    estimates = {}
    for arm, (source, root) in ARMS.items():
        for season in SEASONS:
            panel = read_partition(BASE / source / season / "data", "test", ATTENTION_INPUTS)
            models = {run: keras.saving.load_model(root / season / run / "model.keras", compile=False) for run in runs}
            estimates[arm, season] = measure(models, panel, pool_ensemble=False)
    lines = ["", "## Concentration by training configuration", "",
             "Each cell gives the mean largest attention weight, with equal weight for each opening. "
             "All configurations in this table used seed 42.", "",
             "| Model | Teammate, as-of | Teammate, final | Opponent, as-of | Opponent, final |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for run, name in runs.items():
        cells = [np.mean([estimates[arm, season][run][stage]["mean_top_weight"] for season in SEASONS])
                 for stage in STAGES for arm in ARMS]
        lines.append(f"| {name} | " + " | ".join(f"{peak:.2%}" for peak in cells) + " |")
    return lines


def main():
    lines = ["# Attention with same-season final player statistics", "",
             "The original five neural seeds use a separate refitted ridge for each feature policy. "
             "Each active query player with at least two eligible recipients counts equally. In each of "
             "the ten seed pairs, the four heads are matched on that fold’s earlier validation games. "
             "Agreement measures how often the matched heads select the same player in the opening games.", "",
             "| Opening | Profiles | Stage | Player rows per head | Mean largest weight | Cross-seed agreement |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    estimates = []
    for season in SEASONS:
        stats, roles, assists = calculate(season)
        estimates.append(stats)
        for (arm, stage), (n, peak, agree) in stats.items():
            lines.append(f"| {season} | {arm} | {stage.title()} | {n:,} | {peak:.2%} | {agree:.2%} |")
    for arm in ARMS:
        for stage in STAGES:
            peak, agree = np.mean([fold[arm, stage][1:] for fold in estimates], axis=0)
            lines.append(f"| Equal-season mean | {arm} | {stage.title()} | — | {peak:.2%} | {agree:.2%} |")
    lines += ["", "## Recipient profiles on the 2025–26 opening", "",
              "For both feature policies these contrasts describe the recipient using the same end-of-season "
              "basketball statistics, translated back from the training scaler. Individual fields can be "
              "clipped or imputed during preparation. Each entry is the shift from allocating attention by shared seconds, "
              "using the same eligible players. Rates are per 100 possessions. Usage and center-position "
              "weight are percentage-point differences. The table gives the median across the five fits, "
              "with all heads matched on validation to the as-of seed-42 reference.", "",
              "| Stage | Head | Profiles | Points | Assists | Rebounds | Three-point attempts | Usage | Minutes/game | Center |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage in STAGES:
        for h in range(4):
            for arm in ARMS:
                values = " | ".join(f"{x:+.2f}" for x in roles[arm, stage][h])
                lines.append(f"| {stage.title()} | {h+1} | {arm} | {values} |")
    rates, baseline, total = assists
    lines += ["", "## Observed assist recipients on the 2025–26 opening", "",
              f"The check covers {total:,} reconciled assists. Given the passer, each head ranks eligible "
              f"teammates after excluding the passer. Picking by shared playing time achieved {baseline:.2%} "
              "top-choice accuracy. Exact ties split credit.", ""]
    for arm in ARMS:
        a = np.array([rates[arm, seed] for seed in SEEDS])
        lines.append(f"- {arm} profiles yielded {a.min():.2%} to {a.max():.2%} across the 20 teammate heads.")
    lines += variant_concentration()
    lines += ["", "Run from the repository root once the checkpoints for both profile policies are available.", "",
              "```sh", "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_final_attention",
              "```"]
    Path(__file__).with_name("OPENING_SEASON_END_ATTENTION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
