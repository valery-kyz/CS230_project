"""Measure reproducibility of teammate selections across the five original models."""

import json
from itertools import combinations, permutations
from pathlib import Path

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from ..whole_game_attention_comparison import read_partition
from .opening_asof_data import ROOT as ASOF_ROOT
from .opening_forward_ridge import ROOT


SEEDS = (42, 142, 242, 342, 442)
SEASON = "2026-27"
REPORT = Path(__file__).with_name("OPENING_FIVE_SEED_ATTENTION.md")


def attention_rows(model, panel):
    """Keep both teams' active player rows with two or more eligible recipients."""
    chunks = []
    for start in range(0, len(panel["game_id"]), 64):
        batch = {key: panel[key][start:start + 64] for key in ATTENTION_INPUTS}
        details = inspect_attention(model, batch)
        for side in ("home", "away"):
            active = batch[f"{side}_weights"] > 0
            eligible = active[:, :, None] & active[:, None, :] & (batch[f"{side}_coplay"] > 0)
            result = details[f"{side}_teammate"]
            np.testing.assert_array_equal(eligible, result["pair_mask"])
            np.testing.assert_array_equal(eligible.diagonal(axis1=-2, axis2=-1), active)
            weights = np.asarray(result["attention_weights"])
            selected = eligible.sum(axis=-1) >= 2
            rows = weights.swapaxes(1, 2)[selected]
            if rows.shape[1] != 4 or not np.isfinite(rows).all() or (rows < 0).any():
                raise ValueError("Invalid four-head attention rows")
            np.testing.assert_array_equal(np.where(eligible[selected][:, None, :], 0, rows), 0)
            np.testing.assert_allclose(rows.sum(axis=-1), 1., rtol=0, atol=1e-6)
            chunks.append(rows)
    return np.concatenate(chunks)


def compare(panels, seeds=SEEDS):
    val_picks, opening_rows = {}, {}
    protocol = None
    for seed in seeds:
        folder = "forward" if seed == 42 else f"forward_seed_{seed}"
        path = ROOT / SEASON / folder / "original"
        settings = json.loads((path / "result.json").read_text())
        if settings["training_seed"] != seed or settings["model"] != "original":
            raise ValueError(f"Unexpected model at {path}")
        current = (settings["data_manifest_sha256"], settings["protocol"])
        if protocol is not None and protocol != current:
            raise ValueError(f"Different training inputs or ridge offsets at {path}")
        protocol = current
        model = keras.saving.load_model(path / "model.keras", compile=False)
        val_picks[seed] = attention_rows(model, panels["validation"]).argmax(axis=-1)
        opening_rows[seed] = attention_rows(model, panels["test"])

    opening_picks = {seed: rows.argmax(axis=-1) for seed, rows in opening_rows.items()}
    agreements = []
    for a, b in combinations(seeds, 2):
        counts = (val_picks[a][:, :, None] == val_picks[b][:, None, :]).sum(axis=0)
        heads = np.arange(counts.shape[0])
        order = max(permutations(heads), key=lambda p: counts[heads, p].sum())
        heldout_matches = int((opening_picks[a] == opening_picks[b][:, order]).sum())
        agreements.append((a, b, tuple(h + 1 for h in order), heldout_matches))
    return opening_rows, agreements


def report(panels, rows, agreements):
    nrows, nheads, _ = next(iter(rows.values())).shape
    denominator = nrows * nheads
    per_seed_peak = {seed: weights.max(axis=-1).mean(dtype=np.float64) for seed, weights in rows.items()}
    consensus = np.mean([weights.mean(axis=1, dtype=np.float64) for weights in rows.values()], axis=0)
    agreement = [count / denominator for _, _, _, count in agreements]
    lines = [
        "# Teammate attention across five training seeds", "",
        f"The comparison covers {len(panels['test']['game_id'])} games in the 2026–27 opening. "
        f"Each model contributes {nrows:,} player-game rows across both teams and {denominator:,} "
        "player-head rows. Each active query player has at least two eligible players, including their own slot.", "",
        f"Individual heads assigned an average of **{np.mean(list(per_seed_peak.values())):.2%}** to their "
        f"top recipient. Pooling all {len(rows)*nheads} head distributions for the same player gives a mean "
        f"largest weight of **{consensus.max(axis=-1).mean():.2%}**. This pooled map summarizes how the "
        "members allocate attention. The ensemble predicts by averaging game win probabilities.", "",
        "| Seed | Mean largest weight within a head |", "| --- | ---: |",
    ]
    lines.extend(f"| {seed} | {peak:.2%} |" for seed, peak in per_seed_peak.items())
    lines += [
        "", "## Reproducibility of the selected player", "",
        f"For each of the {len(agreements)} seed pairs, we compared all 24 possible head matchings on the "
        f"{len(panels['validation']['game_id'])} prior validation games and fixed the matching with the most "
        "agreement. The opening-game table counts when a pair of matched heads selected the same teammate "
        "for the same player. An exact tie within a row goes to the first eligible slot attaining the maximum. "
        "Across seed pairs, the mean agreement was "
        f"**{np.mean(agreement):.2%}**, ranging from **{min(agreement):.2%}** to **{max(agreement):.2%}**.", "",
        "| Seeds | Second seed's heads matched to the first seed's heads 1–4 | Same top player | Agreement |",
        "| --- | --- | ---: | ---: |",
    ]
    for a, b, order, count in agreements:
        lines.append(f"| {a} and {b} | {', '.join(map(str, order))} | {count:,}/{denominator:,} | {count/denominator:.2%} |")
    lines += ["", "## Reproduction", "",
              "With the five original forward models saved, run from the repository root.", "",
              "```sh", "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_five_seed_attention", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    panels = {s: read_partition(ASOF_ROOT / SEASON / "data", s, ATTENTION_INPUTS) for s in ("validation", "test")}
    rows, agreements = compare(panels)
    REPORT.write_text(report(panels, rows, agreements))
