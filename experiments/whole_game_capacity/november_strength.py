"""Compare preseason team strengths with strengths updated using prior days' scores."""

from pathlib import Path

import numpy as np
import pandas as pd


BOX_SCORES = (Path(__file__).resolve().parents[2] / "project/data/raw_9seasons/boxscores"
              / "player_game_stats.parquet")
PRIOR_GAMES = 10


def strength_picks(frame):
    """Return static and rolling home-win picks aligned to the supplied 2026–27 games."""
    players = pd.read_parquet(BOX_SCORES, columns=["game_id", "team_id", "is_home", "pts"],
                              filters=[("season", "=", "2025-26"), ("season_type", "=", "Regular Season")])
    points = players.groupby(["game_id", "team_id", "is_home"]).pts.sum(min_count=1).reset_index()
    home = points.loc[points.is_home].set_index("game_id", verify_integrity=True)
    away = points.loc[~points.is_home].set_index("game_id", verify_integrity=True)
    if len(home) != 1230 or not home.index.equals(away.index) or points.pts.isna().any():
        raise ValueError("Expected complete home and away scores for all 1,230 games in 2025–26")
    margin = (home.pts - away.pts).astype(float)
    team_margins = pd.concat([pd.Series(margin.to_numpy(), index=home.team_id),
                              pd.Series(-margin.to_numpy(), index=away.team_id)])
    totals = team_margins.groupby(level=0).agg(["count", "mean"])
    if len(totals) != 30 or not totals["count"].eq(82).all():
        raise ValueError("Expected 82 scores for each of the 30 teams")
    prior = totals["mean"].to_dict()
    home_advantage = margin.mean()

    games = frame.reset_index(drop="game_id" in frame.columns)
    if games.game_id.isna().any() or games.game_id.duplicated().any():
        raise ValueError("Expected one outcome per game ID")
    static = np.empty(len(games), dtype=bool)
    rolling = np.empty(len(games), dtype=bool)
    margins = {team: 0. for team in prior}
    counts = {team: 0 for team in prior}
    dates = pd.to_datetime(games.game_date, errors="raise").dt.normalize()
    if dates.isna().any() or not np.isfinite(games.actual_margin).all():
        raise ValueError("Expected a date and final scoring margin for every game")
    for _, day in games.groupby(dates, sort=True):
        for game in day.itertuples():
            h, a = game.home_team_id, game.away_team_id
            static[game.Index] = prior[h] - prior[a] + home_advantage > 0
            home_strength = (PRIOR_GAMES * prior[h] + margins[h]) / (PRIOR_GAMES + counts[h])
            away_strength = (PRIOR_GAMES * prior[a] + margins[a]) / (PRIOR_GAMES + counts[a])
            rolling[game.Index] = home_strength - away_strength + home_advantage > 0
        # Finish all picks for this calendar day before revealing any of its results.
        for game in day.itertuples():
            margins[game.home_team_id] += game.actual_margin
            margins[game.away_team_id] -= game.actual_margin
            counts[game.home_team_id] += 1
            counts[game.away_team_id] += 1
    return static, rolling
