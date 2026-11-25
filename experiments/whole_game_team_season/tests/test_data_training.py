from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data as source
from experiments.whole_game_player_vectors.tests.fixture import make_data
from experiments.whole_game_small_team import data, train


def season_fixture(directory):
    directory = make_data(directory)
    seasons = {
        "train":["2020-21","2020-21","2021-22","2021-22","2020-21","2021-22"],
        "dev":["2020-21","2022-23","2021-22"],
        "test":["2020-21","2022-23","2021-22"],
    }
    slots = pd.read_parquet(directory/"player_minutes_audit.parquet")
    prepared = source.read(directory/"config.json")
    for split, values in seasons.items():
        path = directory/f"{split}_audit.parquet"
        audit = pd.read_parquet(path)
        audit["season"] = values
        if split == "train":
            # The same franchise plays on the opposite side in another game.
            audit.loc[1,["home_team_id","away_team_id"]] = [200,100]
            for side, team in (("home",200),("away",100)):
                slots.loc[slots["split"].eq(split) & slots.array_index.eq(1) & slots.side.eq(side),"team_id"] = team
        audit.to_parquet(path,index=False)
        prepared["output_sha256"][path.name] = source.file_hash(path)
    slots.to_parquet(directory/"player_minutes_audit.parquet",index=False)
    train.base.write_json(directory/"config.json",prepared)
    return directory


class SeasonDataTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = season_fixture(self.root/"input")

    def tearDown(self):
        keras.backend.clear_session()

    def test_season_identities_are_train_only_shared_across_sides_and_distinct_across_seasons(self):
        original_load, original_read = np.load, pd.read_parquet
        def guard_load(path,*args,**kwargs):
            self.assertNotEqual(Path(path).name,"test.npz")
            return original_load(path,*args,**kwargs)
        def guard_read(path,*args,**kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertEqual(kwargs.get("columns"),source.IDENTITY_COLUMNS)
            return original_read(path,*args,**kwargs)
        with patch.object(np,"load",side_effect=guard_load),patch.object(pd,"read_parquet",side_effect=guard_read):
            cache = data.load_cache(self.directory,team_scope="season")
            global_cache = data.load_cache(self.directory)
        self.assertEqual(cache["team_scope"],"season")
        self.assertEqual(global_cache["team_scope"],"global")
        self.assertEqual(cache["team_vocabulary"],{
            "2020-21|100":1,"2020-21|200":2,"2021-22|100":3,"2021-22|200":4})
        training = cache["splits"]["train"].features
        self.assertEqual(training["home_team_id"][0,0],training["away_team_id"][1,0])
        self.assertNotEqual(training["home_team_id"][0,0],training["home_team_id"][2,0])
        for side in ("home","away"):
            # A known franchise in a season absent from training is unknown.
            self.assertEqual(cache["splits"]["dev"].features[f"{side}_team_id"][1,0],0)
        self.assertEqual(cache["vocabulary"],global_cache["vocabulary"])
        for split in ("train","dev"):
            for key in cache["splits"][split].features:
                if not key.endswith("_team_id"):
                    np.testing.assert_array_equal(cache["splits"][split].features[key],
                                                  global_cache["splits"][split].features[key])

    def test_malformed_seasons_and_unknown_scope_are_rejected(self):
        path = self.directory/"train_audit.parquet"
        original = pd.read_parquet(path)
        for invalid in ("2020","2020-22","2020-21 ",None):
            with self.subTest(season=invalid):
                frame = original.copy()
                frame.loc[0,"season"] = invalid
                frame.to_parquet(path,index=False)
                prepared = source.read(self.directory/"config.json")
                prepared["output_sha256"][path.name] = source.file_hash(path)
                train.base.write_json(self.directory/"config.json",prepared)
                with self.assertRaises(ValueError):
                    data.load_cache(self.directory,team_scope="season")
        with self.assertRaises(ValueError):
            data.load_cache(self.directory,team_scope="calendar_year")

    def test_season_training_persists_scope_and_evaluation_refuses_wrong_identity_mapping(self):
        initial = []
        for scope in ("global","season"):
            output = self.root/f"fit_{scope}"
            cache = data.load_cache(self.directory,team_scope=scope)
            metrics = train.run(self.directory,output,dict(epochs=1,batch_size=2,threads=1,
                experiment_name=f"test_{scope}",model_config=dict(dropout=0.,kernel_l2=.001)),
                cache=cache,team_scope=scope)
            saved = source.read(output/"config.json")
            self.assertEqual(saved["team_scope"],scope)
            self.assertEqual(source.read(output/"team_vocabulary.json"),cache["team_vocabulary"])
            self.assertFalse(metrics["test_evaluated"])
            self.assertEqual(set(saved["initial_components"]),{
                "player_embeddings","player_encoder","outcome_head","home_logit"})
            initial.append(saved["initial_components"])
            network = keras.models.load_model(output/"best.keras")
            self.assertEqual(network.get_layer("team_embeddings").embeddings.shape,
                             (len(cache["team_vocabulary"])+1,4))
        self.assertEqual(initial[0],initial[1])
        before = (output/"best.keras").read_bytes()
        with self.assertRaises(ValueError):
            train.evaluate(output,cache=data.load_cache(self.directory,training=False,team_scope="global"))
        result = train.evaluate(output)
        self.assertEqual(result["metrics"]["examples"],3)
        self.assertEqual(before,(output/"best.keras").read_bytes())
        self.assertTrue(source.read(output/"metrics.json")["test_evaluated"])


if __name__ == "__main__":
    unittest.main()
