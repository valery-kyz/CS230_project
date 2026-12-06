"""Seasons admitted by the demo and the profile snapshot used for each."""


def _season(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


GAME_PHASES = ("Regular Season", "Playoffs")
TRAINING_WINDOWS = (3, 6, 9)
COMPARISON_TIMINGS = ("opening-fill", "season-end")
DEMO_TRAINING_SEASONS = TRAINING_WINDOWS[-1]
DEMO_PROFILE_TIMING = "opening-fill"

# Map each game season to the preceding player-profile season.
PROFILE_SEASON_BY_GAME = {
    _season(year): _season(year - 1) for year in range(2017, 2026)
}
GAME_SEASONS = tuple(PROFILE_SEASON_BY_GAME)
PROFILE_SEASONS = tuple(PROFILE_SEASON_BY_GAME.values())


def profile_sources(prior_season, game_season, game_phase, timing):
    """Return the allowed snapshots in lookup order for one completed game."""
    opening = (prior_season, "Regular Season")

    if timing == "opening":
        return (opening,)
    if game_phase not in GAME_PHASES:
        raise ValueError("A season-end profile requires a Regular Season or Playoffs game phase")

    final = (game_season, game_phase)
    if timing == "opening-fill":
        return opening, final
    if timing == "season-end":
        return (final,)
    raise ValueError(f"Unknown profile timing: {timing}")
