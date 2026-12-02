"""Run the final five-fit model on one prepared game."""

import argparse
import csv
import json
from pathlib import Path

import keras
import numpy as np

from .models import coplay  # Register custom Keras layers for loading.


DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "reproduction"


def example_for_game(bundle, manifest, game_id):
    with (bundle / manifest["answers"]).open(newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["game_id"] == game_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one example for game ID {game_id}; found {len(matches)}")
    row = matches[0]
    return bundle / manifest["examples"] / row["file"], {
        key: row[key] for key in ("game_id", "date", "matchup")
    }


def read_input(path, shapes):
    inputs = {}
    with np.load(path, allow_pickle=False) as saved:
        for name, shape in shapes.items():
            values = np.asarray(saved[name], dtype=np.float32)
            if values.shape != tuple(shape) or not np.isfinite(values).all():
                raise ValueError(f"{name} needs finite values with shape {tuple(shape)}")
            if name.endswith("weights") and ((values < 0).any() or not np.isclose(values.sum(), 1.0)):
                raise ValueError(f"{name} needs nonnegative minute shares summing to one")
            if name.endswith("coplay") and (values < 0).any():
                raise ValueError(f"{name} needs nonnegative shared seconds")
            inputs[name] = values[None, ...]
    return inputs


def predict(bundle, manifest, inputs):
    if len(manifest["members"]) != 5:
        raise ValueError("The ensemble needs five saved fits")
    probabilities = []
    for name in manifest["members"]:
        model = keras.saving.load_model(bundle / name, compile=False, safe_mode=True)
        logit = float(np.asarray(model(inputs, training=False)["total_logit"]).reshape(-1)[0])
        probabilities.append(float(np.exp(-np.logaddexp(0.0, -logit))))
    probability = float(np.mean(probabilities))
    return {"ensemble_home_win_probability": probability,
            "predicted_winner": "home" if probability > 0.5 else "away"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--game-id", help="ID from the 100-example index")
    source.add_argument("--input", type=Path, help="New prepared game vector (.npz)")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads((DEFAULT_BUNDLE / "manifest.json").read_text())
        path, description = (example_for_game(DEFAULT_BUNDLE, manifest, args.game_id)
                             if args.game_id else (args.input, {}))
        result = {**description, **predict(DEFAULT_BUNDLE, manifest,
                                          read_input(path, manifest["input_shapes"]))}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (csv.Error, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
