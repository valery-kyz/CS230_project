"""Compare the four teammate heads for Edwards's last appearance in the 2025–26 opening fold."""

import json
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from . import teammate_projection_model  # Register the saved projection backbones.
from .opening_fold_data import ROOT


EDWARDS = 1630162
FOLD = ROOT / "2025-26"
MODELS = (("original", "Original"), ("key_mlp", "Two-layer keys"),
          ("qk_tanh", "Tanh on queries and keys"), ("tanh_k", "Tanh + two-layer keys"))


def load_game():
    data = FOLD / "data"
    games = pd.read_parquet(data / "games.parquet", filters=[("partition", "==", "test")])
    roster = pd.read_parquet(data / "rosters.parquet", filters=[("game_id", "in", games.game_id.tolist())])
    appearances = roster.loc[roster.player_id.eq(EDWARDS) & roster.weight.gt(0), ["game_id", "side", "slot"]]
    game = games.merge(appearances, on="game_id", validate="one_to_one").sort_values(["game_date", "game_id"]).iloc[-1]
    if game.game_id != "0022500064":
        raise ValueError(f"Unexpected latest Edwards appearance: {game.game_id}")
    with np.load(data / "test.npz") as archive:
        np.testing.assert_equal(archive["game_id"][game.row], game.game_id)
        inputs = {key: archive[key][game.row:game.row + 1] for key in ATTENTION_INPUTS}

    raw = Path(json.loads((data / "manifest.json").read_text())["raw_directory"])
    team = roster.loc[roster.game_id.eq(game.game_id) & roster.side.eq(game.side) & roster.weight.gt(0)]
    names = pd.read_parquet(raw / "profiles/profiles.parquet",
                            columns=["season", "season_type", "player_id", "player_name"],
                            filters=[("player_id", "in", team.player_id.tolist())])
    team = team.merge(names, left_on=["profile_season", "profile_season_type", "player_id"],
                      right_on=["season", "season_type", "player_id"], how="left", validate="one_to_one")
    np.testing.assert_array_equal(team.sort_values("slot").slot,
                                  np.flatnonzero(inputs[f"{game.side}_weights"][0] > 0))
    if team.player_name.isna().any() or team.player_name.duplicated().any():
        raise ValueError("Expected one name per active roster slot")
    overlap = inputs[f"{game.side}_coplay"][0, game.slot]
    team = team.assign(shared=overlap[team.slot]).sort_values(["shared", "slot"], ascending=[False, True])
    matchup = pd.read_parquet(raw / "stints/discovered_games.parquet",
                              filters=[("game_id", "==", game.game_id)], columns=["away_team_abbr", "home_team_abbr"])
    (away, home), = matchup.itertuples(index=False, name=None)
    subtitle = f"{away} at {home}   ·   {pd.Timestamp(game.game_date):%B %d, %Y}"
    return game, inputs, team, subtitle


def read_matrices(game, inputs, team):
    matrices = {}
    slots = team.slot.to_numpy()
    expected_mask = (inputs[f"{game.side}_weights"][0] > 0) & (inputs[f"{game.side}_coplay"][0, game.slot] > 0)
    for variant, _ in MODELS:
        model = keras.saving.load_model(FOLD / variant / "model.keras", compile=False)
        details = inspect_attention(model, inputs)[f"{game.side}_teammate"]
        weights = np.asarray(details["attention_weights"])[0, :, game.slot, :]
        mask = np.asarray(details["pair_mask"])[0, game.slot, :]
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_equal(weights.shape, (4, len(mask)))
        np.testing.assert_array_equal(weights[:, ~mask], 0)
        np.testing.assert_allclose(weights[:, slots].sum(axis=1), 1, atol=1e-6, rtol=0)
        if not np.all((weights >= 0) & (weights <= 1)):
            raise ValueError(f"Invalid teammate attention weight in {variant}")
        matrices[variant] = np.ma.array(weights[:, slots].T, mask=np.broadcast_to(~mask[slots, None], (len(slots), 4)))
    return matrices


def draw(subtitle, team, matrices, path):
    palette = LinearSegmentedColormap.from_list("attention", ["#f1f5f8", "#bbdce5", "#6fb1c1", "#25748e", "#163f61"])
    palette.set_bad("#e3e3e3")
    fig = plt.figure(figsize=(8.3, 8.4), facecolor="white")
    panels = fig.add_gridspec(2, 2, left=.24, right=.97, top=.798, bottom=.126, wspace=.16, hspace=.31)
    fig.text(.025, .969, "Teammate attention for Anthony Edwards", weight="bold", fontsize=20, va="top", color="#17364a")
    fig.text(.026, .921, subtitle, fontsize=13, va="top", color="#375262")
    fig.text(.026, .888, "Attention weight (%)   ·   Ridge + co-play models", fontsize=11, va="top", color="#375262")
    targets = [f"{p.player_name} (self)" if p.player_id == EDWARDS else p.player_name for p in team.itertuples()]
    for panel, (variant, title) in enumerate(MODELS):
        ax = fig.add_subplot(panels[panel])
        matrix = matrices[variant]
        ax.imshow(matrix, cmap=palette, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        ax.set_title(title, fontsize=12, weight="bold", pad=6, color="#17364a")
        ax.xaxis.tick_top()
        ax.set_xticks(range(4), [f"H{i}" for i in range(1, 5)], fontsize=9)
        ax.set_yticks(range(len(targets)), targets, fontsize=10)
        ax.tick_params(axis="y", labelleft=panel % 2 == 0)
        ax.set_xticks(np.arange(-.5, 4), minor=True)
        ax.set_yticks(np.arange(-.5, len(targets)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (p, head), weight in np.ndenumerate(matrix.data):
            if matrix.mask[p, head]:
                label = "—"
            elif 0 < weight < .001:
                label = "<0.1"
            else:
                label = f"{100 * weight:.1f}".removesuffix(".0")
            ax.text(head, p, label, ha="center", va="center", fontsize=9,
                    color="white" if weight >= .67 else "#172e41")
    fig.text(.026, .074, "Each head’s column sums to 100% before rounding. Players are ordered by minutes shared with Edwards.",
             fontsize=9.4, color="#375262")
    fig.text(.026, .048, "Head numbers are local to each model.",
             fontsize=9.4, color="#375262")
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    game, inputs, team, subtitle = load_game()
    draw(subtitle, team, read_matrices(game, inputs, team), ROOT / "tanh_key_edwards.png")
