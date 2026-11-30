"""Check portable bundles against the selected model before export."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nba_lineup_demo.data.prepare import prepare
from nba_lineup_demo.inference import Bundle, load_bundle
from nba_lineup_demo.train import save_bundle, train
from tests.fixtures import write_fixture


class TrainingOutputTest(unittest.TestCase):
    def test_existing_output_is_preserved_before_loading_data_or_fitting(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            output.mkdir()
            marker = output / "run.json"
            marker.write_bytes(b"preserved run")
            with patch("nba_lineup_demo.train._read_partition") as read_partition, \
                    patch("nba_lineup_demo.train.ridge.fit_ridge") as fit_ridge:
                with self.assertRaisesRegex(ValueError, "output directory must be empty"):
                    train(root / "missing-data", output, model="ridge")
            read_partition.assert_not_called()
            fit_ridge.assert_not_called()
            self.assertEqual(marker.read_bytes(), b"preserved run")
            self.assertEqual(list(output.iterdir()), [marker])

    def test_new_and_precreated_empty_output_directories_are_accepted(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = write_fixture(root)
            data = root / "data"
            prepare(raw, data)
            for name, precreate in (("new-run", False), ("empty-run", True)):
                with self.subTest(precreated=precreate):
                    output = root / name
                    if precreate:
                        output.mkdir()
                    result = train(data, output, model="ridge")
                    self.assertEqual(result["model_ids"], ["ridge"])
                    run = json.loads((output / "run.json").read_text())
                    self.assertEqual(run["tensorflow_intra_op_threads"], 4)
                    self.assertTrue((output / "ridge" / "model.keras").is_file())


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        raw = write_fixture(cls.root)
        data_dir = cls.root / "data"
        prepare(raw, data_dir)
        cls.game_path = cls.root / "game.json"
        cls.game = json.loads(cls.game_path.read_text())
        game = pd.read_parquet(data_dir / "games.parquet").set_index("game_id").loc["0000000001"]
        with np.load(data_dir / f"{game['partition']}.npz", allow_pickle=False) as data:
            cls.prepared = {key: data[key][int(game["row"])] for key in data.files
                            if key not in ("game_id", "margin", "home_win")}
        cls.prepared_path = cls.root / "prepared.json"
        cls.prepared_path.write_text(json.dumps({key: val.tolist() for key, val in cls.prepared.items()}))
        cls.run_dir = cls.root / "run"
        cls.before = {}

        def capture(model, directory, schema, preprocessor):
            bundle = Bundle(model, schema, preprocessor)
            cls.before[bundle.model_id] = bundle.predict_prepared(cls.prepared)
            save_bundle(model, directory, schema, preprocessor)

        with patch("nba_lineup_demo.train.save_bundle", side_effect=capture):
            train(data_dir, cls.run_dir, epochs=1)

    def _predict_in_child(self, model_id, request, prepared=False):
        args = [
            sys.executable, "-m", "nba_lineup_demo", "predict",
            "--bundle", str(self.run_dir / model_id), "--input", str(request),
        ]
        if prepared:
            args.append("--prepared")
        child = subprocess.run(args, cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        return json.loads(child.stdout)

    def test_reload_and_raw_prepared_parity(self):
        for model_id, before in self.before.items():
            with self.subTest(model=model_id):
                prepared = self._predict_in_child(model_id, self.prepared_path, prepared=True)
                raw = self._predict_in_child(model_id, self.game_path)
                probability_delta = score_delta = 0.0
                for actual, expected in ((prepared, before), (raw, prepared)):
                    self.assertEqual(actual.keys(), expected.keys())
                    self.assertEqual(actual["model_id"], model_id)
                    self.assertEqual(actual["predicted_winner"], expected["predicted_winner"])
                    key = "home_win_probability"
                    difference = abs(actual[key] - expected[key])
                    self.assertLessEqual(difference, 1e-6)
                    probability_delta = max(probability_delta, difference)
                    for score in actual.keys() - {"model_id", "predicted_winner", key}:
                        np.testing.assert_allclose(actual[score], expected[score], atol=1e-6, rtol=1e-6)
                        score_delta = max(score_delta, abs(actual[score] - expected[score]))
                if model_id == "ridge_coplay_attention":
                    self.assertAlmostEqual(raw["total_logit"], raw["base_logit"] + raw["correction_logit"])
                print(f"{model_id} parity: probability delta {probability_delta:.3g}, "
                      f"score delta {score_delta:.3g}, exact winner agreement")

    def test_profile_season_and_missing_profile(self):
        bundle = load_bundle(self.run_dir / "coplay_attention")
        prepared = {**self.prepared, "home": self.prepared["home"].copy()}
        prepared["home"][0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            bundle.predict_prepared(prepared)
        request = deepcopy(self.game)
        player = next(row for row in request["home"] if row.get("profile") and row["minutes"] > 0)
        profile = player["profile"]
        fields = ("season", "season_type")
        for field in fields:
            original = profile[field]
            profile[field] = "2025-26" if field == "season" else "Playoffs"
            with self.assertRaisesRegex(ValueError, "Regular Season profile"):
                bundle.predict_raw(request)
            profile[field] = original
        player.pop("profile")
        packed = bundle.prepare_raw(request)
        index = bundle.preprocessor["feature_names"].index("has_season_profile")
        active = sorted(row["player_id"] for row in request["home"] if row["minutes"] > 0)
        slot = active.index(player["player_id"])
        self.assertEqual(packed["home"][slot, index], 0)
        np.testing.assert_array_equal(packed["home_weights"], self.prepared["home_weights"])
        self.assertTrue(np.isfinite(bundle.predict_raw(request)["home_win_probability"]))

    def test_comparison_bundle_requires_correct_profile_phase(self):
        bundle = load_bundle(self.run_dir / "coplay_attention")
        request = deepcopy(self.game)
        bundle.schema["profile_timing"] = "opening-fill"
        request["season_type"] = "Playoffs"
        players = [player["profile"] for side in ("home", "away") for player in request[side]
                   if "profile" in player]
        players[0].update(season=request["season"], season_type="Playoffs")
        np.testing.assert_array_equal(bundle.prepare_raw(request)["home"], self.prepared["home"])
        bundle.schema["profile_timing"] = "season-end"
        with self.assertRaisesRegex(ValueError, "2017-18 Playoffs profile"):
            bundle.prepare_raw(request)
        for profile in players:
            profile.update(season=request["season"], season_type="Playoffs")
        np.testing.assert_array_equal(bundle.prepare_raw(request)["home"], self.prepared["home"])
