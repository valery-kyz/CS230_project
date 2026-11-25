"""Shared NBA game IDs and source exclusion codes."""

import pandas as pd


NO_EXACT_LINEUP = "no_valid_exact_5v5_intervals_in_cached_rotations"


def normalize_game_id(value) -> str:
    """Return a ten-digit NBA ID, including IDs read as integer-valued floats."""
    if value is None or pd.isna(value):
        raise ValueError("Missing game ID")
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text.isdigit() or len(text) > 10:
        raise ValueError(f"Invalid game ID: {value}")
    return text.zfill(10)
