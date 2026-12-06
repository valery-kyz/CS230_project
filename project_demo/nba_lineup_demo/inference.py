"""Load a saved model and score a raw or already prepared game."""

from dataclasses import dataclass
import json
from pathlib import Path

import keras
import numpy as np

from .data.prepare import active_roster_order, pad_game_inputs
from .data.profiles import clean_profile_rows, transform
from .models import coplay, ridge  # Register custom layers for safe loading.
from .seasons import profile_sources


def outcome(scores):
    """Return the model's decision logit, probability, and home-win flag."""
    logits = np.asarray(scores.get("total_logit", scores.get("logit")), dtype=np.float64)
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    return logits, probabilities, probabilities > 0.5


@dataclass
class Bundle:
    model: keras.Model
    schema: dict
    preprocessor: dict

    @property
    def model_id(self):
        return self.schema["model_id"]

    def score_batch(self, prepared):
        inputs = {name: prepared[name] for name in self.schema["input_shapes"]}

        return {key: np.asarray(value).reshape(-1)
                for key, value in self.model(inputs, training=False).items()}

    def predict_prepared(self, prepared):
        inputs = {}

        # Add a batch dimension after checking the saved input shapes.
        for name, shape in self.schema["input_shapes"].items():
            array = np.asarray(prepared[name], dtype=np.float32)
            if array.shape != tuple(shape) or not np.isfinite(array).all():
                raise ValueError(f"{name} needs finite values with shape {tuple(shape)}")
            inputs[name] = array[None, ...]

        scores = self.score_batch(inputs)
        _, probability, home_win = outcome(scores)

        response = {
            "model_id": self.model_id,
            "home_win_probability": float(probability[0]),
            "predicted_winner": "home" if home_win[0] else "away",
        }

        # Include the score fields produced by this model.
        fields = {
            "ridge": ("margin",),
            "coplay_attention": ("logit",),
            "ridge_coplay_attention": ("base_logit", "correction_logit", "total_logit"),
        }
        response.update({key: float(scores[key][0]) for key in fields[self.model_id]})

        return response

    def predict_raw(self, game):
        return self.predict_prepared(self.prepare_raw(game))

    def prepare_raw(self, game):
        """Apply the bundle's preparation rules to one completed game."""
        # Use only profiles allowed by the model's training policy.
        prior_season = self.schema["profile_season_by_game"].get(game["season"])
        if prior_season is None:
            raise ValueError(f"Unknown game season: {game['season']}")
        allowed_profiles = profile_sources(prior_season, game["season"], game.get("season_type"),
                                           self.schema.get("profile_timing", "opening"))

        width = self.schema["roster_width"]
        profiles, minutes, order = {}, {}, {}
        active_ids = {}

        # Align the active players and normalize their features.
        for side in ("home", "away"):
            roster = game[side]
            ids = np.asarray([player["player_id"] for player in roster], dtype=np.float64)
            weights = np.array([player["minutes"] for player in roster], dtype=np.float64)
            order[side] = active_roster_order(ids, weights)
            active_ids[side] = set(ids[order[side]])

            stats = []
            for player in roster:
                profile = player.get("profile")
                if profile is None:
                    stats.append(None)
                else:
                    if (profile["season"], profile["season_type"]) not in allowed_profiles:
                        expected = " or ".join(f"{season} {phase}" for season, phase in allowed_profiles)
                        raise ValueError(f"Player {player['player_id']} needs a {expected} profile")
                    stats.append(profile["stats"])

            clean = clean_profile_rows(
                [stats[i] for i in order[side]], self.schema["feature_plan"],
                self.schema["profile_feature_descriptors"],
            )
            profiles[side] = transform(clean, self.preprocessor)
            minutes[side] = weights[order[side]]

        if active_ids["home"] & active_ids["away"]:
            raise ValueError("An active player appears on both teams")

        # Reorder the observed co-play matrices in the same player order.
        overlaps = {}
        for name, row, column in (
            ("home_coplay", "home", "home"),
            ("away_coplay", "away", "away"),
            ("cross_coplay", "home", "away"),
        ):
            if name not in self.schema["input_shapes"]:
                continue
            values = np.asarray(game[name], dtype=np.float32)
            shape = (len(game[row]), len(game[column]))
            if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{name} needs finite nonnegative seconds with shape {shape}")
            overlaps[name] = values[np.ix_(order[row], order[column])]

        return pad_game_inputs(profiles["home"], profiles["away"], minutes["home"],
                               minutes["away"], width, overlaps or None)


def load_bundle(path):
    """Load a trusted bundle once for reuse across requests."""
    path = Path(path)
    schema = json.loads((path / "schema.json").read_text())
    preprocessor = json.loads((path / "preprocessing.json").read_text())
    model = keras.saving.load_model(path / "model.keras", compile=False, safe_mode=True)

    return Bundle(model, schema, preprocessor)
