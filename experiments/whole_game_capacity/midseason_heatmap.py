"""Plot every native head for Anthony Edwards in his latest game in the held-out panel."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from ..whole_game_teammate_pre_norm.forward import RAW, build_panel, load_panel
from .midseason_data import DATA


EDWARDS = 1630162
MODELS = (("hybrid_42", "Ridge + co-play"), ("standalone_42", "Standalone co-play · seed 42"),
          ("standalone_142", "Standalone co-play · seed 142"))


def render_game(data_dir, models, output_dir):
    games, profiles = load_panel()
    game, home, away, overlap = max(
        (row for row in games if EDWARDS in row[1].player_id.values or EDWARDS in row[2].player_id.values),
        key=lambda row: (row[0]["game_date"], row[0]["game_id"]),
    )
    data, _ = build_panel(data_dir, [(game, home, away, overlap)], profiles)
    inputs = {key: data[key] for key in ATTENTION_INPUTS}
    details = {name: inspect_attention(models[name], inputs) for name, _ in MODELS}
    side = "home" if EDWARDS in home.player_id.values else "away"
    ours, theirs = (home, away) if side == "home" else (away, home)
    (query,) = np.flatnonzero(ours.player_id.to_numpy() == EDWARDS)

    stints = pd.read_parquet(RAW / "stints/nba_5v5_stints.parquet", filters=[("game_id", "==", game["game_id"])])
    names = {}
    for team in ("home", "away"):
        for i in range(1, 6):
            ids, labels = (stints[f"{team}_player_{i}_{key}"] for key in ("id", "name"))
            names.update(zip(ids, labels, strict=True))
    matchup = f"{stints.away_team_abbr.iloc[0]} at {stints.home_team_abbr.iloc[0]}"
    date = pd.Timestamp(game["game_date"]).strftime("%B %d, %Y")
    for stage, roster in (("teammate", ours), ("opponent", theirs)):
        labels = [names[player_id] for player_id in roster.player_id]
        order = sorted(range(len(roster)), key=lambda i: labels[i].casefold())
        targets = [labels[i] for i in order]
        matrices = {}
        for model, _ in MODELS:
            direction = details[model][f"{side}_{stage}"]
            weights = np.asarray(direction["attention_weights"])[0, :, query, :len(roster)]
            mask = np.asarray(direction["pair_mask"])[0, query, :len(roster)]
            np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-6)
            np.testing.assert_array_equal(weights[:, ~mask], 0.)
            matrices[model] = np.ma.array(weights[:, order], mask=np.broadcast_to(~mask[order], weights.shape))
        title = f"Anthony Edwards’s {stage} attention"
        draw(title, f"{matchup}  ·  {date}", targets, matrices, output_dir / f"edwards_{stage}_attention.png")
    return game["game_id"]


def draw(title, subtitle, targets, matrices, path):
    colors = LinearSegmentedColormap.from_list("weight", ["#f2f7fb", "#b6dbe5", "#559eaf", "#155675", "#173a5b"])
    colors.set_bad("#dededb")
    fig = plt.figure(figsize=(8.9, 8.3), facecolor="white")
    grid = fig.add_gridspec(3, 1, left=.08, right=.985, bottom=.13, top=.83, hspace=.56)
    fig.text(.013, .973, title, fontsize=21, weight="bold", va="top", color="#183347")
    fig.text(.015, .925, subtitle, fontsize=13, color="#42555f")
    for i, (model, name) in enumerate(MODELS):
        ax = fig.add_subplot(grid[i])
        values = matrices[model]
        ax.imshow(values, vmin=0, vmax=1, cmap=colors, aspect="auto", interpolation="nearest")
        ax.set_title(name, fontsize=13, loc="left", pad=7, weight="bold")
        ax.set_yticks(range(4), [f"H{h}" for h in range(1, 5)], fontsize=11)
        ax.set_xticks(range(len(targets)))
        if i == 2:
            ax.set_xticklabels([label.replace(" ", "\n", 1) for label in targets], fontsize=9.3)
        else:
            ax.set_xticklabels([])
        ax.set_xticks(np.arange(-.5, len(targets)), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (head, key), value in np.ndenumerate(values.data):
            if values.mask[head, key]:
                text = "—"
            elif 0 < value < .001:
                text = "<0.1"
            else:
                text = f"{value * 100:.1f}".removesuffix(".0")
            ax.text(key, head, text, ha="center", va="center", fontsize=10,
                    color="white" if value >= .64 and not values.mask[head, key] else "#142c3d")
    fig.text(.015, .043, "Weights are percentages rounded to one decimal place. Gray dashes mark players who shared no court time.",
             fontsize=10, color="#314955")
    fig.text(.015, .017, "The ensemble averages the two standalone win probabilities. Head numbers are local to each model.",
             fontsize=10, color="#314955")
    fig.savefig(path, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    models = {name: keras.saving.load_model(DATA.parent / name / "model.keras", compile=False) for name, _ in MODELS}
    render_game(DATA, models, DATA.parent)
