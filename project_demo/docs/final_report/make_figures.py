"""Build the CS230 report figures from the saved chronological 2026–27 experiments.

From the repository root:
    PYTHONPATH=project_demo:. .venv/bin/python project_demo/docs/final_report/make_figures.py
"""
import json
from itertools import combinations, permutations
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
from experiments.whole_game_assist_head.labels import TARGETS, dense_labels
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


def weight_overlap(first, second):
    """Mean common weight for each combination of heads on the same player rows."""
    shared = np.minimum(first[:, :, None, :], second[:, None, :, :])
    return shared.sum(axis=-1).mean(axis=0)


def match_heads(overlap):
    heads = np.arange(len(overlap))
    return max(permutations(heads), key=lambda order: overlap[heads, order].sum())


def describe_head_overlap(validation, opening):
    same_number, matched, cases = [], [], []
    for first, second in combinations(range(len(SEEDS)), 2):
        before = weight_overlap(validation[first], validation[second])
        after = weight_overlap(opening[first], opening[second])
        order = match_heads(before)
        same_number.append(after.diagonal().mean())
        matched.append(after[np.arange(len(order)), order].mean())
        cases.extend((before[i, j], after[i, j], SEEDS[first], i + 1, SEEDS[second], j + 1)
                     for i, j in enumerate(order))
    before, after, first_seed, first_head, second_seed, second_head = max(cases, key=lambda case: case[0])
    print(f"Opening teammate weight overlap: {np.mean(same_number):.2%} by number, "
          f"{np.mean(matched):.2%} after validation matching.")
    print(f"Strongest validation match: seed {first_seed} head {first_head} and "
          f"seed {second_seed} head {second_head}, {before:.2%} validation and {after:.2%} opening overlap.")


def aligned_matrices():
    """Match teammate heads on validation and keep the opening matrices for reference head 2."""
    val = read_partition(PANEL, "validation", ATTENTION_INPUTS)
    test = read_partition(PANEL, "test", ATTENTION_INPUTS)
    per_seed, probabilities = [], []
    val_rows, opening_rows = [], []
    ridge = None
    for seed in SEEDS:
        model = keras.saving.load_model(member(seed) / "model.keras", compile=False)
        val_rows.append(attention_rows(model, val))
        head = match_heads(weight_overlap(val_rows[0], val_rows[-1]))[1]
        matrices = {"home": [], "away": []}
        rows = []
        base, total = [], []
        for start in range(0, len(test["game_id"]), 64):
            batch = {k: test[k][start:start + 64] for k in ATTENTION_INPUTS}
            details = inspect_attention(model, batch)
            prediction = model(batch, training=False)
            base.extend(np.asarray(prediction["base_logit"]).ravel())
            total.extend(np.asarray(prediction["total_logit"]).ravel())
            for side in matrices:
                detail = details[side + "_teammate"]
                all_weights = np.asarray(detail["attention_weights"])
                eligible_rows = np.asarray(detail["pair_mask"]).sum(axis=-1) >= 2
                rows.append(all_weights.swapaxes(1, 2)[eligible_rows])
                weights = all_weights[:, head]
                np.testing.assert_allclose(weights.sum(axis=-1)[batch[side + "_weights"] > 0], 1, atol=1e-6)
                np.testing.assert_array_equal(np.where(batch[side + "_coplay"] == 0, weights, 0), 0)
                matrices[side].append(weights)
        opening_rows.append(np.concatenate(rows))
        per_seed.append({s: np.concatenate(rows) for s, rows in matrices.items()})
        base_probabilities = np.exp(-np.logaddexp(0, -np.asarray(base)))
        if ridge is None:
            ridge = base_probabilities
        np.testing.assert_array_equal(base_probabilities, ridge)
        probabilities.append(np.exp(-np.logaddexp(0, -np.asarray(total))))
    describe_head_overlap(val_rows, opening_rows)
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


def row_shares(matrix):
    totals = matrix.sum(axis=-1, keepdims=True, dtype=float)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)


def select_pair(test, members, rosters, assists):
    """Choose a pair on the early opening dates and return its later games."""
    games = pd.read_parquet(PANEL / "games.parquet", filters=[("partition", "==", "test")]).sort_values("row")
    np.testing.assert_array_equal(games.game_id, test["game_id"])
    assert games.game_date.is_monotonic_increasing
    cutoff = games.game_date.iloc[len(games) // 2]
    games = games.set_index("row", verify_integrity=True)
    profiles = pd.read_parquet(
        CURRENT / "profiles/profiles.parquet",
        columns=["player_id", "player_name", "POSITION_G", "POSITION_C", "base_pg_GP",
                 "base_pg_AST", "base_pg_REB", "base_pg_FGM", "base_pg_MIN"],
        filters=[("season", "==", "2025-26"), ("season_type", "==", "Regular Season")],
    )
    records = []
    for (row, side), active in rosters.groupby(["row", "side"], sort=True):
        game = games.loc[row]
        roster = active.sort_values("slot").merge(profiles, on="player_id", how="left", validate="one_to_one")
        prior = roster.source.eq("prior").to_numpy()
        stats_available = prior & roster.base_pg_GP.ge(25).to_numpy()
        passing, rebounds = roster.base_pg_AST.to_numpy(), roster.base_pg_REB.to_numpy()
        guards = stats_available & roster.POSITION_G.eq(1).to_numpy() & roster.POSITION_C.eq(0).to_numpy() & (passing >= 4)
        centers = stats_available & roster.POSITION_C.eq(1).to_numpy() & (rebounds >= 5)
        if not guards.any() or not centers.any():
            continue
        slots = roster.slot.to_numpy()
        index = np.ix_(slots, slots)
        seconds = test[side + "_coplay"][row][index].astype(float)
        np.fill_diagonal(seconds, 0)
        by_time = row_shares(seconds)
        rate = (roster.base_pg_FGM / roster.base_pg_MIN.where(roster.base_pg_MIN.gt(0))).to_numpy(float)
        by_time_and_rate = row_shares(seconds * np.nan_to_num(rate, nan=np.nanmedian(rate)))
        observed = assists[row, 0 if side == "home" else 1][index]
        matrices = np.stack([m[side][row][index] for m in members])
        mean = matrices.mean(axis=0, dtype=np.float64)
        top = matrices.argmax(axis=-1)
        for guard in np.flatnonzero(guards):
            total_assists = observed[guard].sum()
            for center in np.flatnonzero(centers & (seconds[guard] > 0)):
                if passing[guard] <= passing[center] or rebounds[guard] >= rebounds[center]:
                    continue
                records.append(dict(
                    row=row, game=game.game_id, date=game.game_date, side=side,
                    team=game[f"{side}_team_id"], guard=roster.player_id.iat[guard], center=roster.player_id.iat[center],
                    enough_time=seconds[guard, center] >= 12 * 60,
                    majority=int(np.sum(top[:, guard] == center)) >= 3, attention=mean[guard, center],
                    assists=observed[guard, center], total_assists=total_assists,
                    expected=total_assists * by_time[guard, center],
                    expected_with_rate=total_assists * by_time_and_rate[guard, center],
                ))
    candidates = pd.DataFrame(records)
    keys = ["team", "guard", "center"]
    early = candidates.loc[candidates.date.lt(cutoff)].groupby(keys).agg(
        overlap_games=("enough_time", "sum"), agreement_games=("majority", "sum"),
        assists=("assists", "sum"), expected=("expected", "sum"), weight=("attention", "mean"),
    )
    eligible = early.loc[early.overlap_games.ge(4) & early.agreement_games.ge(3) &
                         early.assists.ge(6) & early.weight.ge(.5) & early.assists.gt(early.expected)]
    excess = (eligible.assists - eligible.expected) / np.sqrt(eligible.expected)
    team, guard, center = excess.idxmax()
    later = candidates.loc[candidates.date.ge(cutoff) & candidates.team.eq(team) &
                           candidates.guard.eq(guard) & candidates.center.eq(center)]
    names = profiles.set_index("player_id").player_name
    print(f"Selected {names.loc[guard]} to {names.loc[center]} among {len(eligible)} pairs "
          f"using games before {cutoff}.")
    print(f"Later: {len(later)} games; {later.assists.sum():.0f}/{later.total_assists.sum():.0f} assists; "
          f"expected {later.expected.sum():.2f} by time and {later.expected_with_rate.sum():.2f} with scoring rate; "
          f"majority top pick in {later.majority.sum()} games.")
    return later


def pooled_matrices(test, members, rosters, assists, examples):
    """Map every game roster into one player order and keep all players in those games."""
    roster = rosters.set_index(["row", "side"]).loc[list(zip(examples.row, examples.side))]
    players = roster.groupby("player_id").minutes.sum().sort_values(ascending=False).index
    all_seconds, all_weights, all_assists = np.zeros((3, len(players), len(players)), dtype=float)
    names = {}
    for case in examples.itertuples():
        active = roster.loc[(case.row, case.side), :]
        slots = active.slot.to_numpy()
        local_index = np.ix_(slots, slots)
        players_index = players.get_indexer(active.player_id)
        pooled_index = np.ix_(players_index, players_index)
        seconds = test[case.side + "_coplay"][case.row][local_index]
        weights = np.mean([m[case.side][case.row][local_index] for m in members], axis=0, dtype=float)
        all_seconds[pooled_index] += seconds
        all_weights[pooled_index] += weights * np.diag(seconds)[:, None]
        all_assists[pooled_index] += assists[case.row, 0 if case.side == "home" else 1][local_index]
        box = pd.read_parquet(CURRENT / f"boxscores/cache/{SEASON}/{case.game}_boxscore_traditional.parquet",
                              columns=["personId", "firstName", "familyName"])
        names.update(zip(box.personId, box.firstName + " " + box.familyName))
    for matrix in (all_seconds, all_weights, all_assists):
        np.fill_diagonal(matrix, 0)
    guard, center = players.get_indexer([examples.guard.iat[0], examples.center.iat[0]])
    matrices = [np.ma.masked_array(row_shares(matrix), mask=(all_seconds == 0) | (matrix.sum(axis=1) == 0)[:, None])
                for matrix in (all_seconds, all_weights, all_assists)]
    np.testing.assert_equal(all_assists[guard, center], examples.assists.sum())
    print("Boxed cell shares:", [f"{matrix[guard, center]:.2%}" for matrix in matrices])
    return [names[player] for player in players], matrices, guard, center


def head_matrix():
    test, members, ridge, ensemble = aligned_matrices()
    corrections(test, ridge, ensemble)
    rosters = pd.read_parquet(PANEL / "rosters.parquet", filters=[("partition", "==", "test")])
    assists = dense_labels(test, rosters, pd.read_parquet(TARGETS / "pairs.parquet"))
    examples = select_pair(test, members, rosters, assists)
    names, matrices, guard, center = pooled_matrices(test, members, rosters, assists, examples)
    palette = LinearSegmentedColormap.from_list("mass", ["#f5fbfb", "#a2cfce", "#398e8c", "#064e55"])
    palette.set_bad("#d7dadd")
    selection = np.arange(len(names))
    columns = sorted(set(selection[::2]) | {center})
    rows = [f"{i + 1}   {name}" for i, name in enumerate(names)]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.65))
    fig.subplots_adjust(left=.258, right=.995, top=.92, bottom=.255, wspace=.12)
    titles = ["Shared time", "Learned attention", "Recorded assists"]
    for index, (ax, matrix, title) in enumerate(zip(axes, matrices, titles, strict=True)):
        image = ax.imshow(matrix, cmap=palette, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
        ax.set_xticks(columns, [col + 1 for col in columns], fontsize=6.2)
        ax.get_xticklabels()[columns.index(center)].set_weight("bold")
        ax.set_yticks(selection, rows if index == 0 else [], fontsize=6.8)
        if index == 0:
            ax.get_yticklabels()[guard].set_weight("bold")
        ax.tick_params(which="both", length=0, pad=2)
        edges = np.arange(len(names) + 1) - .5
        ax.set_xticks(edges, minor=True)
        ax.set_yticks(edges, minor=True)
        ax.grid(which="minor", color="white", linewidth=.45)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.add_patch(Rectangle((center - .5, guard - .5), 1, 1, fill=False, clip_on=False,
                               edgecolor=ORANGE, linewidth=1.4, zorder=4))
        ax.text(.5, -.222, f"{matrix[guard, center]:.0%}", transform=ax.transAxes,
                ha="center", va="center", fontsize=8, color=ORANGE, fontweight="bold")
    fig.text(.243, .107, "Boxed pair", ha="right", va="center", fontsize=7, color=ORANGE)
    bar = fig.colorbar(image, cax=fig.add_axes([.41, .053, .4, .024]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    bar.ax.tick_params(labelsize=6, pad=1, length=1.3)
    fig.savefig(OUT / "head-matrix.pdf")
    plt.close(fig)


if __name__ == "__main__":
    loss_curves()
    head_matrix()
