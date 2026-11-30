"""Reconstruct each ridge training design using preprocessing from a dated prefix."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import PROFILE_KEYS, clean_profile_rows, fit_training_profiles, load_feature_plan, transform
from .chronological_data import RAW
from .opening_asof_data import fallback_vectors


class ForwardRidgeFeatures:
    """Use original player histories and minutes, with preprocessing fixed at each inner cutoff."""

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        manifest = json.loads((self.data_dir / "manifest.json").read_text())
        self.timing = manifest["profile_timing"]
        if self.timing not in ("asof-missing", "closing"):
            raise ValueError(f"Unsupported profile timing {self.timing!r}")
        self.width = manifest["roster_width"]
        self.plan = load_feature_plan()
        self.descriptors = manifest["profile_feature_descriptors"]
        train = [("partition", "==", "train")]
        self.games = pd.read_parquet(self.data_dir / "games.parquet", filters=train).sort_values("row").reset_index(drop=True)
        np.testing.assert_array_equal(self.games.row, np.arange(len(self.games)))
        if not self.games.game_date.is_monotonic_increasing or not self.games.game_id.is_unique:
            raise ValueError("Training games must be unique and ordered chronologically")
        self.roster = pd.read_parquet(self.data_dir / "rosters.parquet", filters=train)
        np.testing.assert_array_equal(self.games.game_id.to_numpy()[self.roster.row], self.roster.game_id)
        if self.timing == "closing":
            raw = pd.read_parquet(self.data_dir / "profiles.parquet")
            profile_index = pd.MultiIndex.from_frame(raw[PROFILE_KEYS])
            if not profile_index.is_unique or not profile_index.is_monotonic_increasing:
                raise ValueError("Expected a sorted bank of unique season-final profiles")
            np.testing.assert_array_equal(self.roster.profile_season, self.games.season.to_numpy()[self.roster.row])
            np.testing.assert_array_equal(self.roster.profile_season_type, self.games.season_type.to_numpy()[self.roster.row])
            keys = pd.MultiIndex.from_frame(self.roster[["profile_season", "profile_season_type", "player_id"]])
            self.roster["archive_row"] = profile_index.get_indexer(keys)
            np.testing.assert_array_equal(self.roster.archive_row, self.roster.profile_row)
            np.testing.assert_array_equal(self.roster.archive_row.lt(0), self.roster.source.eq("missing"))
            self.profiles = raw[self.plan["feature_names"]].to_numpy(dtype=np.float64)
            return

        # Sorted (season, player) keys give the same order as the original fitted preprocessing state.
        raw = pd.read_parquet(RAW / "profiles/profiles.parquet", filters=[("season_type", "==", "Regular Season")])
        raw = raw.sort_values(["season", "player_id"]).reset_index(drop=True)
        self.profiles = clean_profile_rows(raw, self.plan, self.descriptors)
        profile_index = pd.MultiIndex.from_frame(raw[["season", "player_id"]])
        keys = pd.MultiIndex.from_frame(self.roster[["last_profile_season", "player_id"]])
        self.roster["archive_row"] = profile_index.get_indexer(keys)
        np.testing.assert_array_equal(self.roster.archive_row.lt(0), self.roster.source.eq("newcomer"))
        past = self.roster.last_profile_season.notna()
        if (self.roster.loc[past, "last_profile_season"] >= self.roster.loc[past, "season"]).any():
            raise ValueError("A profile came from the player's current or a later season")
        history = self.roster.history_last_date.notna()
        if (self.roster.loc[history, "history_last_date"] >= self.roster.loc[history, "game_date"]).any():
            raise ValueError("A player history extends into the game date")

        # Training-time priors advance by whole date. For an inner scoring block, freeze them
        # at its fitting boundary, just as the outer validation and opening cohorts do.
        player_keys = ["game_id", "player_id"]
        beginners = self.roster.loc[self.roster.source.eq("newcomer"), [*player_keys, "row", "minutes"]]
        boxes = pd.read_parquet(RAW / "boxscores/player_game_stats.parquet", columns=[*player_keys, "pts"])
        beginners = beginners.merge(boxes, on=player_keys, how="left", validate="one_to_one")
        if beginners.pts.isna().any():
            raise ValueError("Missing box-score points in the newcomer prior")
        sums = beginners.groupby("row").agg(appearances=("minutes", "size"), minutes=("minutes", "sum"),
                                             points=("pts", "sum"))
        self.population = sums.reindex(self.games.row, fill_value=0).cumsum()

    def _asof_fallback(self, missing, state, fit_end, score_end):
        missing = missing.copy()
        if score_end > fit_end:
            counts = self.population.iloc[fit_end - 1]
            if not counts.appearances or not counts.minutes:
                raise ValueError("Fitting prefix needs at least one newcomer appearance for its population prior")
            holdout = missing.row.ge(fit_end)
            missing.loc[holdout, "population_mpg"] = counts.minutes / counts.appearances
            missing.loc[holdout, "population_ppm"] = counts.points / counts.minutes
        return fallback_vectors(missing, self.profiles, state, self.plan, self.descriptors)

    def design(self, fit_end, score_end):
        """Return rows [0, score_end), with the scaler fitted on profiles used by [0, fit_end)."""
        if not 0 < fit_end <= score_end <= len(self.games):
            raise ValueError("Expected a nonempty fitting prefix followed by an optional scoring block")
        for boundary in (fit_end, score_end):
            if boundary < len(self.games) and self.games.game_date.iat[boundary - 1] == self.games.game_date.iat[boundary]:
                raise ValueError("Fit and score cutoffs must fall between complete dates")
        roster = self.roster.loc[self.roster.row.lt(score_end)]
        snapshot = roster.archive_row.ge(0) if self.timing == "closing" else roster.source.eq("prior")
        fit_keys = np.unique(roster.loc[snapshot & roster.row.lt(fit_end), "archive_row"])
        state = fit_training_profiles(self.profiles[fit_keys], self.plan, self.descriptors)
        self.last_profile_count = len(fit_keys)
        self.last_scaler_digest = sha256((json.dumps(state, indent=2, allow_nan=False) + "\n").encode()).hexdigest()

        n = len(self.profiles)
        profile_row = roster.archive_row.to_numpy().copy()
        if self.timing == "closing":
            fallback = transform(clean_profile_rows([None], self.plan, self.descriptors), state)
            profile_row[~snapshot.to_numpy()] = n
        else:
            fallback = self._asof_fallback(roster.loc[~snapshot], state, fit_end, score_end)
            profile_row[~snapshot.to_numpy()] = np.arange(n, n + len(fallback))
        normalized = np.vstack([transform(self.profiles, state), fallback, np.zeros((1, len(self.plan["feature_names"])), np.float32)])
        result = np.zeros((score_end, normalized.shape[1]), dtype=np.float64)
        for side in ("home", "away"):
            take = roster.side.eq(side).to_numpy()
            slots = roster.loc[take, "slot"].to_numpy()
            rows = roster.loc[take, "row"].to_numpy()
            bank = np.full((score_end, self.width), len(normalized) - 1, dtype=np.int64)
            weights = np.zeros(bank.shape, dtype=np.float32)
            bank[rows, slots] = profile_row[take]
            weights[rows, slots] = roster.loc[take, "weight"].to_numpy(dtype=np.float32)
            sign = 1 if side == "home" else -1
            for start in range(0, score_end, 256):
                block = slice(start, min(start + 256, score_end))
                result[block] += sign * np.einsum("bp,bpf->bf", weights[block], normalized[bank[block]], dtype=np.float64)
        return result

    def verify_full_design(self):
        """Validate against the archived inputs and return the full-prefix training design."""
        design = self.design(len(self.games), len(self.games))
        if self.last_scaler_digest != sha256((self.data_dir / "preprocessing.json").read_bytes()).hexdigest():
            raise ValueError("Full-prefix preprocessing differs from the saved training transform")
        with np.load(self.data_dir / "train.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["game_id"], self.games.game_id)
            home = np.einsum("bp,bpf->bf", data["home_weights"], data["home"], dtype=np.float64)
            away = np.einsum("bp,bpf->bf", data["away_weights"], data["away"], dtype=np.float64)
            np.testing.assert_allclose(design, home - away, rtol=0, atol=1e-10)
        return design
