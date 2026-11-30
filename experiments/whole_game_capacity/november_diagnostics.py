"""Compare frozen model performance on whole dates through and after November 13."""

from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import score
from ..whole_game_teammate_pre_norm.forward import RAW, build_panel, load_panel
from .midseason_attention import measure
from .midseason_data import DATA
from .midseason_report import DIRS
from .november_strength import strength_picks


def main():
    frame = pd.read_parquet(DATA.parent / "predictions-forward.parquet").set_index("game_id", verify_integrity=True)
    teams = pd.read_parquet(RAW / "stints/nba_games.parquet").set_index("game_id", verify_integrity=True)
    frame = frame.join(teams[["home_team_id", "away_team_id", "pbp_final_home", "pbp_final_away"]], validate="one_to_one")
    np.testing.assert_array_equal(frame.actual_margin, frame.pbp_final_home - frame.pbp_final_away)
    frame["prior_pick"], frame["updated_pick"] = strength_picks(frame)
    panel, profiles = load_panel()
    models = {name: keras.saving.load_model(DATA.parent / path / "model.keras", compile=False)
              for name, path in DIRS.items()}
    before = frame.game_date <= "2026-11-13"
    rows, by_margin = [], []
    for selection in (before, ~before):
        f = frame.loc[selection]
        games = [g for g in panel if g[0]["game_id"] in f.index]
        data, coverage = build_panel(DATA, games, profiles)
        f = f.loc[data["game_id"]]
        y = f.home_win.to_numpy(bool)
        hybrid = score(models["hybrid"], data, ATTENTION_INPUTS)
        np.testing.assert_allclose(np.exp(-np.logaddexp(0., -hybrid["total_logit"])), f.hybrid_home_win_probability,
                                   atol=1e-7, rtol=0)
        p = f.ensemble_home_win_probability.to_numpy()
        correct = (p > .5) == y
        confidence = np.maximum(p, 1-p)
        sharp = measure(models, data)["ensemble"]
        def record(hits):
            return f"{int(hits.sum())}/{len(hits)} ({hits.mean():.1%})"
        rows.append({
            "Ensemble winner accuracy": record(correct),
            "Ensemble win log loss": f"{-np.log(np.where(y, p, 1-p)).mean():.4f}",
            "Average ensemble confidence in selected team": f"{confidence.mean():.1%}",
            "Ensemble picks with at least 75% confidence": record(correct[confidence >= .75]),
            "Home team won": record(y),
            "Ridge alone from the refitted hybrid": record((hybrid["base_logit"] > 0) == y),
            "Refitted ridge plus attention": record((hybrid["total_logit"] > 0) == y),
            "Team strength from prior season only": record(f.prior_pick.to_numpy() == y),
            "Team strength updated through the previous day": record(f.updated_pick.to_numpy() == y),
            "Player minutes covered by prior profiles": f"{coverage:.2%}",
            "Mean largest teammate weight, ensemble members": f"{sharp['teammate']['mean_top_weight']:.2%}",
            "Mean largest opponent weight, ensemble members": f"{sharp['opponent']['mean_top_weight']:.2%}",
        })
        categories = pd.cut(f.actual_margin.abs(), [0,5,10,20,np.inf], labels=["1–5","6–10","11–20","21+"])
        by_margin.append(pd.Series(correct, index=f.index).groupby(categories, observed=True).agg(["sum","size","mean"]))
    early, late = by_margin
    mix_only = np.average(early["mean"], weights=late["size"])
    lines = ["# November 2026 model performance", "",
             "Both periods use frozen checkpoints from the midseason chronological fit and completed-game rotations. "
             "November 13 was identified after looking at 90-game blocks. These periods use whole calendar dates.", "",
             "| Measure | October 20–November 13 | November 14–28 |", "| --- | ---: | ---: |"]
    lines += [f"| {label} | {val} | {rows[1][label]} |" for label, val in rows[0].items()]
    lines += ["", "## Accuracy by final scoring margin", "",
              "| Final margin | Through November 13 | November 14–28 |", "| --- | ---: | ---: |"]
    for label in early.index:
        a, b = early.loc[label], late.loc[label]
        lines.append(f"| {label} | {int(a['sum'])}/{int(a['size'])} ({a['mean']:.1%}) | "
                     f"{int(b['sum'])}/{int(b['size'])} ({b['mean']:.1%}) |")
    lines += ["", f"Weighting the earlier accuracy within each margin range by the later distribution gives "
              f"{mix_only:.1%} accuracy. Final margins are a postgame description. The calculation quantifies "
              "the association of the changing margin mix with accuracy and is sensitive to the bins.", "",
              "The team-strength benchmark ranks teams by average scoring margin in the 1,230 games of the "
              "2025–26 regular season. Its home adjustment is the prior season’s mean home margin. "
              "The updated version gives that prior rating the weight of ten games and adds only 2026–27 "
              "results available through the preceding day. Both rules use the same home adjustment. "
              "The updated benchmark is an exploratory diagnostic.", "",
              "[Team-strength calculation](november_strength.py) · [Model and data protocol](MIDSEASON.md)"]
    Path(__file__).with_name("NOVEMBER_DIAGNOSTICS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
