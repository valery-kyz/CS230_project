"""Compare the exact showcase model with its 5% shared-time blend."""

import hashlib
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, read_partition
from .forward import build_panel, load_panel
from .frozen_holdout import compare, summarize_fixed


SNAPSHOT = Path("showcase-app/.data/nba-nine-seasons-seed42")
MODEL_ID = "ridge_coplay_attention"
FRACTIONS = (0., .05)


def main():
    reference = REFERENCE / "seed_42"
    directory = reference / "run" / MODEL_ID
    checkpoint = SNAPSHOT / "models" / MODEL_ID / "model.keras"
    payload = checkpoint.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    entry = next(model for model in manifest["models"] if model["id"] == MODEL_ID)
    if payload != (directory / "model.keras").read_bytes() or not entry["checkpoint"].endswith(digest[:12]):
        raise ValueError("Snapshot checkpoint differs from its paired reference or manifest")
    model = keras.saving.load_model(checkpoint, compile=False)
    if model.get_layer("coplay_backbone").teammate.overlap_weight_fraction != 0:
        raise ValueError("Expected the original showcase model")
    data_dir = reference / "data"
    games = pd.read_parquet(data_dir / "games.parquet").set_index("game_id", verify_integrity=True)
    result = {"model": MODEL_ID, "checkpoint": entry["checkpoint"], "sha256": digest, "sets": {}}
    for name in ("validation", "test", "forward", "train"):
        archive = None
        if name == "forward":
            data, coverage = build_panel(data_dir, *load_panel())
            result["forward_minutes_with_previous_season_profile"] = coverage
        else:
            data = read_partition(data_dir, name, ATTENTION_INPUTS)
            expected = games[games.partition == name].sort_values("row")
            np.testing.assert_array_equal(data["game_id"], expected.index)
            np.testing.assert_array_equal(data["home_win"], expected.home_points > expected.away_points)
            if name in ("validation", "test"):
                archive = directory / f"predictions-{name}.parquet"
        frames, attention = compare(model, data, archive, FRACTIONS)
        result["sets"][name] = summarize_fixed([(frames, attention)], FRACTIONS)
        if name == "test":
            result["historical_test_by_season"] = {}
            for season, group in expected.groupby("season"):
                result["historical_test_by_season"][season] = {
                    "games": len(group),
                    "original": frames[0].loc[group.index, ["accuracy", "log_loss"]].mean().to_dict(),
                    "blend": frames[.05].loc[group.index, ["accuracy", "log_loss"]].mean().to_dict(),
                }
    _write_json(Path(__file__).with_name("showcase_blend.json"), result)


if __name__ == "__main__":
    main()
