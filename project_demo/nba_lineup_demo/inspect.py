"""Show the inputs and model diagnostics for one prepared game."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data.profiles import clean_profile_rows
from .inference import load_bundle
from .models.coplay import inspect_attention


def _values(array):
    """Return JSON values, representing unavailable numbers as null."""
    array = np.asarray(array)
    if array.dtype.kind == "f":
        return np.where(np.isfinite(array), array, None).tolist()
    return array.tolist()


def inspect_game(run_dir, model_id, game_id, player_id=None):
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    if model_id not in run["model_ids"]:
        raise ValueError(f"Model {model_id} is not in this run")
    data_dir = run_dir / run["data_dir"]

    # Find the prepared game and the selected player in its roster.
    game_id = str(game_id).zfill(10)
    game_filter = [("game_id", "==", game_id)]
    games = pd.read_parquet(data_dir / "games.parquet", filters=game_filter)
    if games.empty:
        raise ValueError(f"Game {game_id} is not in the prepared cohort")
    game = games.iloc[0]

    rosters = pd.read_parquet(data_dir / "rosters.parquet", filters=game_filter)
    home_roster = rosters.loc[rosters["side"] == "home"].sort_values("slot")
    away_roster = rosters.loc[rosters["side"] == "away"].sort_values("slot")
    player_id = int(home_roster.iloc[0]["player_id"]) if player_id is None else player_id
    matched = rosters.loc[rosters["player_id"] == player_id]
    if matched.empty:
        raise ValueError(f"Player {player_id} is not active in game {game_id}")
    player = matched.iloc[0]

    # Read the exact inputs used for inference.
    bundle = load_bundle(run_dir / model_id)
    with np.load(data_dir / f"{game['partition']}.npz", allow_pickle=False) as partition:
        inputs = {key: partition[key][int(game["row"])] for key in partition.files
                  if key in bundle.schema["input_shapes"] or key.endswith("_coplay")}

    # Look up the profile before normalization for comparison with the model inputs.
    slot = int(player["slot"])
    names = bundle.preprocessor["feature_names"]
    profiles = pd.read_parquet(data_dir / "profiles.parquet", filters=[
        ("season", "==", player["profile_season"]),
        ("season_type", "==", player["profile_season_type"]),
        ("player_id", "==", player_id),
    ])
    if profiles.empty:
        clean = clean_profile_rows(
            [None], bundle.schema["feature_plan"], bundle.schema["profile_feature_descriptors"]
        )[0]
    else:
        clean = profiles.iloc[0][names].to_numpy(dtype=np.float64)

    result = {
        "game_id": game_id, "season": game["season"], "season_type": game["season_type"],
        "partition": game["partition"],
        "home_roster": home_roster[["slot", "player_id", "minutes", "weight"]].to_dict("records"),
        "away_roster": away_roster[["slot", "player_id", "minutes", "weight"]].to_dict("records"),
        "selected_player": {
            "player_id": player_id, "side": player["side"],
            "profile": None if profiles.empty else {
                "season": player["profile_season"], "season_type": player["profile_season_type"],
            },
            "cleaned_before_normalization": dict(zip(names, _values(clean))),
            "after_normalization": dict(zip(names, _values(inputs[player["side"]][slot]))),
        },
        "overlap_seconds": {key: _values(values) for key, values in inputs.items()
                            if key.endswith("_coplay")},
        "prediction": bundle.predict_prepared(inputs),
    }

    # Expose each attention block's diagnostic arrays for the attention models.
    if model_id != "ridge":
        batched = {name: inputs[name][None, ...] for name in bundle.schema["input_shapes"]}
        details = inspect_attention(bundle.model, batched)
        diagnostics = {}
        for key, value in details.items():
            if isinstance(value, dict):
                direction = {part: _values(item[0]) for part, item in value.items()}

                # Masked pairs have no valid log-overlap prior.
                direction["log_overlap_prior"] = np.where(
                    np.asarray(value["pair_mask"][0]),
                    np.asarray(value["log_overlap_prior"][0]), None,
                ).tolist()
                diagnostics[key] = direction
            else:
                diagnostics[key] = _values(value[0])
        result["attention"] = diagnostics
        result["attention_note"] = "Weights route information from keys to a query within each head."

    return result
