"""Build the CS230 report figures from the saved chronological 2026–27 experiments.

From the repository root:
    PYTHONPATH=project_demo:. .venv/bin/python project_demo/docs/final_report/make_figures.py
"""
import json
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from experiments.whole_game_attention_comparison import read_partition
from experiments.whole_game_capacity.basketball_head_traits import match
from experiments.whole_game_capacity.opening_asof_data import CURRENT, ROOT as DATA
from experiments.whole_game_capacity.opening_five_seed_attention import SEASON, SEEDS, attention_rows
from experiments.whole_game_capacity.opening_forward_ridge import ROOT as FIT
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention

OUT = Path(__file__).resolve().parent
PANEL = DATA / SEASON / "data"
TEAL, ORANGE, INK = "#08756d", "#a84820", "#203343"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelcolor": INK,
    "text.color": INK, "axes.edgecolor": "#bac4c8", "axes.linewidth": .55,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .55, "ytick.major.size": 0,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def member(seed):
    folder = "forward" if seed == SEEDS[0] else f"forward_seed_{seed}"
    return FIT / SEASON / folder / "original"


def loss_curves():
    fig, ax = plt.subplots(figsize=(5.5, 1.88))
    fig.subplots_adjust(left=.095, right=.985, bottom=.25, top=.81)
    last_epoch = 0
    for seed in SEEDS:
        hist = json.loads((member(seed) / "history.json").read_text())
        val = np.r_[hist["initial_validation_loss"], hist["val_loss"]]
        train = np.asarray(hist["loss"])
        last_epoch = max(last_epoch, len(train))
        best = hist["selected_epoch"]
        assert len(train) + 1 == len(val) and best == val.argmin()
        ax.plot(np.arange(1, len(val)), train, c=TEAL, lw=.8, alpha=.72)
        ax.plot(np.arange(len(val)), val, c=ORANGE, lw=.8, alpha=.72, ls=(0, (3.2, 1.5)))
        ax.scatter(best, val[best], s=13, c=ORANGE, edgecolor="white", linewidth=.4, zorder=5)
    ax.set_title("Ridge + co-play, five fits", loc="left", fontsize=8, weight="bold", pad=4)
    ax.set_xlabel("Epoch", labelpad=2)
    ax.set_ylabel("Win log loss", labelpad=4)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#dde4e6", linewidth=.5)
    ax.tick_params(labelsize=7, pad=2)
    ax.set_ylim(.47, .65)
    ax.set_yticks([.48, .52, .56, .60, .64])
    ax.set_xlim(-.5, last_epoch + .5)
    handles = [Line2D([], [], color=TEAL, lw=1.3, label="Training"),
               Line2D([], [], color=ORANGE, lw=1.2, ls="--", label="Validation"),
               Line2D([], [], color=ORANGE, ls="", marker="o", ms=3.3, label="Restored checkpoint")]
    fig.legend(handles=handles, ncols=3, frameon=False, loc="lower center", fontsize=7,
               borderaxespad=0, handlelength=1.7, handletextpad=.4, columnspacing=1.5)
    fig.savefig(OUT / "loss-curves.pdf")
    plt.close(fig)


def aligned_matrices():
    """Recreate the published validation alignment; retain only reference teammate head 2."""
    val = read_partition(PANEL, "validation", ATTENTION_INPUTS)
    test = read_partition(PANEL, "test", ATTENTION_INPUTS)
    per_seed, probabilities = [], []
    ridge = None
    reference = None
    for seed in SEEDS:
        model = keras.saving.load_model(member(seed) / "model.keras", compile=False)
        selected = attention_rows(model, val).argmax(axis=-1)
        if reference is None:
            reference = selected
        h = match(reference, selected)[1]
        matrices = {"home": [], "away": []}
        base, total = [], []
        for start in range(0, len(test["game_id"]), 64):
            batch = {k: test[k][start:start + 64] for k in ATTENTION_INPUTS}
            details = inspect_attention(model, batch)
            prediction = model(batch, training=False)
            base.extend(np.asarray(prediction["base_logit"]).ravel())
            total.extend(np.asarray(prediction["total_logit"]).ravel())
            for side in matrices:
                weights = np.asarray(details[side + "_teammate"]["attention_weights"])[:, h]
                np.testing.assert_allclose(weights.sum(axis=-1)[batch[side + "_weights"] > 0], 1, atol=1e-6)
                np.testing.assert_array_equal(np.where(batch[side + "_coplay"] == 0, weights, 0), 0)
                matrices[side].append(weights)
        per_seed.append({s: np.concatenate(rows) for s, rows in matrices.items()})
        base_probabilities = np.exp(-np.logaddexp(0, -np.asarray(base)))
        if ridge is None:
            ridge = base_probabilities
        np.testing.assert_array_equal(base_probabilities, ridge)
        probabilities.append(np.exp(-np.logaddexp(0, -np.asarray(total))))
    return test, per_seed, ridge, np.mean(probabilities, axis=0)


def corrections(test, ridge, ensemble):
    """Find a typical corrected winner by absolute change in probability."""
    corrected = ((ensemble > .5) == test["home_win"]) & ((ridge > .5) != test["home_win"])
    spoiled = ((ensemble > .5) != test["home_win"]) & ((ridge > .5) == test["home_win"])
    shifts = np.abs(ensemble - ridge)
    median = np.median(shifts[corrected])
    distance = np.abs(shifts - median)
    tied = np.flatnonzero(corrected & np.isclose(distance, distance[corrected].min(), rtol=0, atol=1e-12))
    row = min(tied, key=lambda i: test["game_id"][i])
    game = test["game_id"][row]
    data = pd.read_parquet(PANEL / "games.parquet", filters=[("game_id", "==", game)]).iloc[0]
    teams = pd.read_parquet(CURRENT / "stints/discovered_games.parquet", filters=[("game_id", "==", game)]).iloc[0]
    print(f"Corrected {corrected.sum()} and spoiled {spoiled.sum()} picks. Median absolute corrected shift "
          f"{median:.4%}. Example {game}, {teams.away_team_abbr} at {teams.home_team_abbr} on {data.game_date}, "
          f"final away {data.away_points}, home {data.home_points}, home probabilities {ridge[row]:.5%} / {ensemble[row]:.5%}.")


def representative(test, members, ridge, ensemble):
    """Choose the roster nearest median extra weight on centers, using no scores or winners."""
    rosters = pd.read_parquet(PANEL / "rosters.parquet", filters=[("partition", "==", "test")])
    names = pd.read_parquet(CURRENT / "profiles/profiles.parquet",
                            columns=["player_id", "player_name", "season", "season_type"],
                            filters=[("season", "==", "2025-26"), ("season_type", "==", "Regular Season")])
    profiles = json.loads((PANEL / "preprocessing.json").read_text())
    center_col = profiles["feature_names"].index("POSITION_C")
    candidates = []
    for (game, side), active in rosters.loc[rosters.weight.gt(0)].groupby(["game_id", "side"], sort=True):
        if not active.source.eq("prior").all():
            continue
        row, = active.row.unique()
        assert test["game_id"][row] == game
        active = active.sort_values(["minutes", "slot"], ascending=[False, True])
        slots = active.slot.to_numpy()
        centers = test[side][row, slots, center_col]
        assert np.isin(centers, (0, 1)).all()
        if centers.min() == centers.max():
            continue
        index = np.ix_(slots, slots)
        seconds = test[side + "_coplay"][row][index].astype(float)
        exposure = seconds / seconds.sum(axis=-1, keepdims=True)
        matrices = np.stack([m[side][row][index] for m in members])
        avg = matrices.mean(axis=0, dtype=np.float64)
        shift = ((avg - exposure) @ centers).mean()
        candidates.append((shift, game, side, active, centers, exposure, matrices[0], avg))
    median = np.median([entry[0] for entry in candidates])
    shift, game, side, active, centers, *matrices = min(candidates, key=lambda entry: abs(entry[0] - median))
    roster = active.merge(names[["player_id", "player_name"]], on="player_id", how="left", validate="one_to_one")
    assert roster.player_name.notna().all()
    matchup = pd.read_parquet(CURRENT / "stints/discovered_games.parquet", filters=[("game_id", "==", game)]).iloc[0]
    print(f"{len(candidates)} eligible rotations, median shift {median:.5%}. Selected {game}, "
          f"{side} {matchup[side + '_team_abbr']}, {matchup.away_team_abbr} at {matchup.home_team_abbr}, {matchup.game_date}.")
    row, = active.row.unique()
    print(f"Home probabilities: ridge {ridge[row]:.5%}, ensemble {ensemble[row]:.5%}.")
    print(f"Selected mean mass on centers: exposure {(matrices[0] @ centers).mean():.5%}, "
          f"seed 42 {(matrices[1] @ centers).mean():.5%}, five fits {(matrices[2] @ centers).mean():.5%}.")
    for idx in np.flatnonzero(centers):
        print(roster.player_name.iloc[idx], [round(float(m[:, idx].mean()), 4) for m in matrices])
    return roster.player_name.tolist(), centers, matrices


def head_matrix():
    test, members, ridge, ensemble = aligned_matrices()
    corrections(test, ridge, ensemble)
    names, centers, matrices = representative(test, members, ridge, ensemble)
    n = len(names)
    digits = np.arange(1, n + 1)
    indices = np.arange(n)
    palette = LinearSegmentedColormap.from_list("mass", ["#f5fbfb", "#a2cfce", "#398e8c", "#064e55"])
    palette.set_bad("#d7dadd")
    mask = matrices[0] == 0
    labels = [f"{idx}   {name}{' *' if tag else ''}" for idx, name, tag in zip(digits, names, centers, strict=True)]
    query = names.index("Jalen Brunson")
    teammate = names.index("James Wiseman")
    fig = plt.figure(figsize=(5.5, 2.18))
    grid = fig.add_gridspec(1, 3, left=.255, right=.997, top=.88, bottom=.29, wspace=.11)
    titles = ["Playing time alone", "One trained model", "Five-model average"]
    for col, (matrix, title) in enumerate(zip(matrices, titles, strict=True)):
        ax = fig.add_subplot(grid[0, col])
        im = ax.imshow(np.ma.masked_array(matrix, mask=mask), cmap=palette, vmin=0, vmax=1,
                       aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
        ax.set_xticks(indices, digits, fontsize=5.8)
        ax.set_yticks(indices, labels if not col else [], fontsize=6.5)
        ax.tick_params(which="both", length=0, pad=1.5)
        ax.set_xticks(np.arange(n + 1) - .5, minor=True)
        ax.set_yticks(np.arange(n + 1) - .5, minor=True)
        ax.grid(which="minor", color="white", linewidth=.45)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for tick, center in zip(ax.get_xticklabels(), centers, strict=True):
            if center:
                tick.set_weight("bold")
        if col == 0:
            for tick, center in zip(ax.get_yticklabels(), centers, strict=True):
                if center:
                    tick.set_weight("bold")
        ax.add_patch(Rectangle((teammate - .5, query - .5), 1, 1, fill=False, clip_on=False,
                               edgecolor=ORANGE, linewidth=1.4, zorder=4))
        ax.text(.5, -.22, f"{matrix[query, teammate]:.1%}".replace(".0%", "%"),
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color=ORANGE, fontweight="bold")
    fig.text(.24, .16, "Boxed square", ha="right", va="center", fontsize=7, color=ORANGE)
    bar = fig.colorbar(im, cax=fig.add_axes([.375, .07, .35, .027]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks([0,.25,.5,.75,1], labels=["0%", "25%", "50%", "75%", "100%"])
    bar.ax.tick_params(axis="x", labelsize=6.25, pad=1.2, length=1.3)
    fig.savefig(OUT / "head-matrix.pdf")
    plt.close(fig)


if __name__ == "__main__":
    loss_curves()
    head_matrix()
