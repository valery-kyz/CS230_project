"""Check the win-only teammate heads against recorded assist recipients."""

from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_assist_head.assists import head_scores, masks, score_recipients
from ..whole_game_assist_head.labels import TARGETS, dense_labels
from ..whole_game_attention_comparison import read_partition
from .opening_asof_data import ROOT as ASOF_ROOT
from .opening_five_seed_attention import SEASON, SEEDS
from .opening_forward_ridge import ROOT


def check():
    source = ASOF_ROOT / SEASON / "data"
    roster = pd.read_parquet(source / "rosters.parquet")
    pairs = pd.read_parquet(TARGETS / "pairs.parquet")
    audit = pd.read_parquet(TARGETS / "audit.parquet").set_index("game_id", verify_integrity=True)
    rows = []
    for split in ("validation", "test"):
        panel = read_partition(source, split, ATTENTION_INPUTS)
        totals = audit.loc[panel["game_id"], ["reconciled", "official"]].sum()
        labels = dense_labels(panel, roster, pairs)
        if not 0 < labels.sum() <= totals.reconciled <= totals.official:
            raise ValueError(f"Inconsistent assist coverage for {split}")
        labeled_games = int(np.count_nonzero(labels.sum(axis=(1, 2, 3))))
        seconds, _, nonself = masks(panel)
        time_scores = np.log(np.where(nonself, seconds, 1.0).astype(np.float64))
        overlap = score_recipients(time_scores, nonself, labels)["top1"]
        for seed in SEEDS:
            run = "forward" if seed == 42 else f"forward_seed_{seed}"
            model = keras.saving.load_model(ROOT / SEASON / run / "original/model.keras", compile=False)
            scores = head_scores(model, panel)
            rates = [score_recipients(scores[:, :, head], nonself, labels)["top1"] for head in range(4)]
            rows.append([split, seed, labeled_games, len(panel["game_id"]), int(labels.sum()),
                         int(totals.official), overlap, *rates])
    return pd.DataFrame(rows, columns=["split", "seed", "labeled_games", "games", "events", "official",
                                       "overlap", "head_1", "head_2", "head_3", "head_4"])


def report(table):
    lines = [
        "# Do the original teammate heads identify assist recipients?", "",
        "Given the credited passer, each head ranks the other teammates who shared the court with that "
        "player. We compare the top-ranked player with the scorer of each recorded assisted basket. "
        "The shared-time baseline ranks the same players by seconds alongside the passer. Exact ties split "
        "credit. Self is excluded for all methods because a passer cannot assist themselves. The model "
        "originally permits self. This check uses recorded outcomes only for evaluation.", "",
        "| Panel (games with labels / games in panel) | Seed | Assists checked / official | Shared time | Head 1 | Head 2 | Head 3 | Head 4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table.itertuples():
        split = "2026–27 opening" if r.split == "test" else "Prior validation"
        rates = " | ".join(f"{x:.2%}" for x in (r.overlap, r.head_1, r.head_2, r.head_3, r.head_4))
        lines.append(f"| {split} ({r.labeled_games}/{r.games}) | {r.seed} | {r.events:,} / {r.official:,} | {rates} |")
    lines += ["", "Head numbers are native to each fit. Rows use reliably attributed passer-to-scorer "
              "events that match the game's active roster and observed court overlap. Replaying the same games "
              "across seeds reuses the same assists.", "",
              "[Assist label construction](../whole_game_assist_head/labels.py) · "
              "[Receiver ranking](../whole_game_assist_head/assists.py)", "",
              "Run from the repository root with the five original checkpoints and the cached assist labels.", "",
              "```sh", "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_head_assist_check", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("OPENING_HEAD_ASSISTS.md").write_text(report(check()))
