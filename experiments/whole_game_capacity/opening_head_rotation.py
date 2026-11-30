"""Summarize which rotation players receive attention relative to their shared minutes."""

from itertools import permutations
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from ..whole_game_attention_comparison import read_partition
from .opening_asof_data import ROOT as ASOF_ROOT
from .opening_five_seed_attention import SEASON, SEEDS
from .opening_forward_ridge import ROOT


STAGES = ("teammate", "opponent")
REPORT = Path(__file__).with_name("OPENING_HEAD_ROTATION.md")


def leading_three(shares):
    """Split credit at an exact minutes tie for third place."""
    if np.any((shares > 0).sum(axis=1) < 3):
        raise ValueError("Expected at least three active recipients on each team")
    threshold = np.sort(shares, axis=1)[:, -3, None]
    above, tied = shares > threshold, shares == threshold
    remaining = 3 - above.sum(axis=1, keepdims=True)
    return above + tied * remaining / tied.sum(axis=1, keepdims=True)


def summarize(model, panel):
    picks = {stage: [] for stage in STAGES}
    totals = {stage: np.zeros((5, 5)) for stage in STAGES}
    counts = dict.fromkeys(STAGES, 0)
    fully_observed = dict.fromkeys(STAGES, 0)
    for start in range(0, len(panel["game_id"]), 64):
        batch = {key: panel[key][start:start + 64] for key in ATTENTION_INPUTS}
        outputs = inspect_attention(model, batch)
        for side, other in (("home", "away"), ("away", "home")):
            for stage in STAGES:
                if stage == "teammate":
                    seconds = batch[f"{side}_coplay"]
                    recipients = batch[f"{side}_weights"]
                else:
                    seconds = batch["cross_coplay"]
                    if side == "away":
                        seconds = seconds.transpose(0, 2, 1)
                    recipients = batch[f"{other}_weights"]
                masks = (seconds > 0) & (recipients[:, None, :] > 0) & (batch[f"{side}_weights"][:, :, None] > 0)
                result = outputs[f"{side}_{stage}"]
                np.testing.assert_array_equal(result["pair_mask"], masks)
                valid = masks.sum(axis=-1) >= 2
                game, player = np.where(valid)
                weights = np.asarray(result["attention_weights"]).swapaxes(1, 2)[valid].astype(np.float64)
                np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(np.where(masks[valid][:, None, :], 0, weights), 0)
                picks[stage].append(weights.argmax(axis=2))
                counts[stage] += len(weights)
                prior = np.where(masks[valid], seconds[valid], 0).astype(np.float64)
                prior /= prior.sum(axis=1, keepdims=True)
                rows = np.concatenate([weights, prior[:, None, :]], axis=1)
                top_three_mass = np.einsum("rhc,rc->rh", rows, leading_three(recipients)[game])
                totals[stage][:, 0] += top_three_mass.sum(axis=0)
                if stage == "teammate":
                    totals[stage][:, 1] += rows[np.arange(len(player)), :, player].sum(axis=0)
                totals[stage][:, 2] += (0.5 * np.abs(rows - prior[:, None, :])).sum(axis=(0, 2))
                target_side = side if stage == "teammate" else other
                fallback = panel[target_side + "_fallback"][start:start + 64]
                totals[stage][:, 3] += np.einsum("rhc,rc->h", rows, fallback[game])
                complete = ~(fallback[game] & masks[valid]).any(axis=-1)
                fully_observed[stage] += complete.sum()
                totals[stage][:, 4] += top_three_mass[complete].sum(axis=0)
    for stage in STAGES:
        totals[stage][:, :4] /= counts[stage]
        totals[stage][:, 4] /= fully_observed[stage]
    return {s: (totals[s], np.concatenate(picks[s]), fully_observed[s]) for s in STAGES}


def compare():
    data = ASOF_ROOT / SEASON / "data"
    panels = {s: read_partition(data, s, ATTENTION_INPUTS) for s in ("validation", "test")}
    roster = pd.read_parquet(data / "rosters.parquet", columns=["game_id", "slot", "row",
                             "source", "side", "partition", "weight"])
    for split, panel in panels.items():
        for side in ("home", "away"):
            rs = roster.loc[roster.partition.eq(split) & roster.side.eq(side)]
            i, j = rs.row.to_numpy(), rs.slot.to_numpy()
            np.testing.assert_array_equal(panel["game_id"][i], rs.game_id)
            np.testing.assert_allclose(panel[side + "_weights"][i, j], rs.weight, atol=1e-7)
            if rs.duplicated(["row", "slot"]).any() or not rs.source.isin(["newcomer", "older", "prior"]).all():
                raise ValueError("Unexpected source or repeated player slot in roster")
            active = np.zeros_like(panel[side + "_weights"], dtype=bool)
            active[i, j] = True
            np.testing.assert_array_equal(active, panel[side + "_weights"] > 0)
            fallback = np.zeros_like(active)
            fallback[i, j] = rs.source.ne("prior")
            panel[side + "_fallback"] = fallback
    values = {}
    for seed in SEEDS:
        folder = "forward" if seed == SEEDS[0] else f"forward_seed_{seed}"
        model = keras.saving.load_model(ROOT / SEASON / folder / "original/model.keras", compile=False)
        values[seed] = {split: summarize(model, panel) for split, panel in panels.items()}
    return values


def table(stage, values):
    anchor = values[SEEDS[0]]
    val, val_pick, _ = anchor["validation"][stage]
    test, test_pick, complete = anchor["test"][stage]
    aligned, agreements, matching = [], [], []
    heads = np.arange(4)
    for seed in SEEDS:
        peer = values[seed]
        matches = (val_pick[:, :, None] == peer["validation"][stage][1][:, None, :]).sum(axis=0)
        order = max(permutations(heads), key=lambda p: matches[heads, p].sum())
        assert seed != SEEDS[0] or tuple(heads) == order
        peer_vals, peer_picks, peer_complete = peer["test"][stage]
        if peer_complete != complete:
            raise ValueError("Unmatched complete-profile row counts")
        aligned.append(peer_vals[list(order)])
        np.testing.assert_allclose(peer_vals[-1], test[-1], atol=1e-9)
        if seed != SEEDS[0]:
            matching.append(f"{seed} → {', '.join(str(i+1) for i in order)}")
            agreements.append((test_pick == peer_picks[:, order]).mean(axis=0))
    aligned = np.stack(aligned)
    agreements = np.mean(agreements, axis=0)
    lines = [f"## {stage.title()} attention", "",
             f"The opening covers {len(test_pick):,} eligible source-player rows and validation covers "
             f"{len(val_pick):,}. The percentages below use the original seed-42 model.", "",
             "| Head | Top-three minutes, validation / opening | Self, validation / opening | "
             "Prior-year fallback, validation / opening | Attention distance from court time, opening | "
             "Same top recipient as matched peer, opening |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, name in enumerate(["1", "2", "3", "4", "Court-time baseline"]):
        self_mass = f"{val[i,1]:.1%} / {test[i,1]:.1%}" if stage == "teammate" else "—"
        agreement = f"{agreements[i]:.1%}" if i < 4 else "—"
        lines.append(f"| {name} | {val[i,0]:.1%} / {test[i,0]:.1%} | {self_mass} | {val[i,3]:.1%} / {test[i,3]:.1%} | "
                     f"{test[i,2]:.1%} | {agreement} |")
    lines += ["", "Opening differences from the court-time baseline across the five matched versions "
              "of each head, in percentage points. Each cell gives the minimum and maximum across fits.", "",
              "| Seed-42 head | Top-three minutes difference | Self difference | Prior-year fallback difference |",
              "| --- | ---: | ---: | ---: |"]
    delta = 100 * (aligned - test[-1])
    for i in heads:
        def limits(column):
            v = delta[:, i, column]
            return f"{v.min():+.1f} to {v.max():+.1f}"
        self_range = limits(1) if stage == "teammate" else "—"
        lines.append(f"| {i+1} | {limits(0)} | {self_range} | {limits(3)} |")
    lines += ["", f"In the {complete:,} opening rows where all eligible recipients have a prior-year profile, "
              f"the court-time baseline assigns {test[-1,4]:.1%} to the three players with the most minutes. "
              "Heads 1 through 4 of seed 42 assign " + ", ".join(f"{v:.1%}" for v in test[:4,4]) + ". "
              "Across all five matched runs, the ranges in the same order are "
              + ", ".join(f"{min(row):.1%}–{max(row):.1%}" for row in aligned[:,:,4].T) + ".", "",
              "Validation-based head assignments in seed-42 order are " + ". ".join(matching) + ".", ""]
    return lines


if __name__ == "__main__":
    results = compare()
    text = [
        "# Playing time and recipient selection by attention head", "",
        "This analysis uses the 325 earlier validation games and 286 games in the 2026–27 opening. "
        "Within each head and active player row, top-three minutes is the fraction of attention sent to the "
        "three recipients with the most actual minutes on their team in that game. Ties for third receive "
        "fractional credit. Self is the weight a player assigns to their own slot. Prior-year fallback is "
        "the attention mass on recipients whose profiles have the archived data source label older or newcomer. "
        "The court-time baseline "
        "distributes weight in proportion to recorded shared seconds among the same eligible recipients. "
        "Each row has at least two eligible recipients and receives equal weight. Distance from court time is "
        "half the sum of absolute differences between the two distributions.", "",
        "For each stage and seed pair involving seed 42, the permutation of four heads with the most top "
        "recipient agreement on validation is fixed before evaluating the opening. The agreement column "
        "averages the four comparisons with seed 42, using the first maximum in each row for exact ties. "
        "The opponent data record shared court time and do not contain defensive assignments.", "",
    ]
    for stage in STAGES:
        text.extend(table(stage, results))
    text.extend(["## Reproduction", "", "With the five saved original checkpoints, run", "",
                 "```sh", "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_head_rotation",
                 "```", ""])
    REPORT.write_text("\n".join(text))
