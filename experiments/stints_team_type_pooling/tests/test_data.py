from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce import train as base
from experiments.stints_vector_quantized.tests.test_training import prepared_fixture
from experiments.stints_team_type_pooling import data


def fixture(root):
    directory,_,_ = prepared_fixture(root)
    rows = np.arange(32,dtype=np.int64)
    frame = pd.DataFrame(dict(row_index=rows,home_team_id=np.where(rows%2==0,100,200),
        away_team_id=np.where(rows%2==0,200,100),target=np.full(32,np.nan),home_points=np.full(32,np.nan)))
    frame.loc[25,"away_team_id"] = 300
    frame.loc[29,"home_team_id"] = 300
    frame.to_parquet(directory.parent/"stints_audit.parquet",index=False)
    base.write_json(directory/"summary.json",dict(source_stints=32))
    return directory,frame


class TeamIdentityDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory,self.frame = fixture(self.root)

    def test_training_vocabulary_uses_only_training_membership_and_identity_columns(self):
        original_load,original_read = np.load,pd.read_parquet
        def no_test(path,*args,**kwargs):
            self.assertNotEqual(Path(path).name,"test.npz")
            return original_load(path,*args,**kwargs)
        def only_identity(path,*args,**kwargs):
            self.assertEqual(kwargs.get("columns"),data.IDENTITY_COLUMNS)
            return original_read(path,*args,**kwargs)
        with patch.object(np,"load",side_effect=no_test),patch.object(pd,"read_parquet",side_effect=only_identity):
            cache = data.load_cache(self.directory)
        self.assertEqual(cache["team_vocabulary"],{"100":1,"200":2})
        self.assertEqual(cache["num_teams"],3)
        self.assertEqual(set(cache["partitions"]),{"train","dev"})
        train,dev = cache["partitions"]["train"],cache["partitions"]["dev"]
        self.assertEqual(train["home_team_ids"].dtype,np.int64)
        self.assertEqual(train["home_team_ids"].shape,(24,))
        self.assertEqual(train["home_team_ids"][0],train["away_team_ids"][1])
        self.assertEqual(dev["away_team_ids"][1],0)
        self.assertTrue(dev["team_oov"][1])
        self.assertEqual(cache["hashes"],base.provenance(self.directory))
        expected = base.load_partition(self.directory,"train",96)
        for key,value in expected.items():
            np.testing.assert_array_equal(train[key],value)

    def test_test_cache_reads_training_rows_without_training_targets_and_uses_same_semantic_hash(self):
        training = data.load_cache(self.directory)
        original_load,original_read = np.load,pd.read_parquet
        class RowsOnly:
            def __init__(self,archive): self.archive=archive
            def __getattr__(self,key): return getattr(self.archive,key)
            def __enter__(self): return self
            def __exit__(self,*args): return self.archive.__exit__(*args)
            def __getitem__(self,key):
                if key!="row_indices":
                    raise AssertionError("Inference vocabulary must read training membership only")
                return self.archive[key]
        def guard(path,*args,**kwargs):
            archive = original_load(path,*args,**kwargs)
            return RowsOnly(archive) if Path(path).name=="train.npz" else archive
        def only_identity(path,*args,**kwargs):
            self.assertEqual(kwargs.get("columns"),data.IDENTITY_COLUMNS)
            return original_read(path,*args,**kwargs)
        with patch.object(np,"load",side_effect=guard),patch.object(pd,"read_parquet",side_effect=only_identity):
            cache = data.load_cache(self.directory,training=False)
        self.assertEqual(set(cache["partitions"]),{"test"})
        self.assertEqual(cache["team_vocabulary"],training["team_vocabulary"])
        self.assertEqual(cache["team_identity_sha256"],training["team_identity_sha256"])
        self.assertEqual(cache["partitions"]["test"]["home_team_ids"][1],0)
        # Outcome changes and physical row ordering must not change identity hashes.
        shuffled = self.frame.sample(frac=1,random_state=3).copy()
        shuffled["home_points"] = 999
        shuffled["target"] = 999
        shuffled.to_parquet(self.directory.parent/"stints_audit.parquet",index=False)
        again = data.load_cache(self.directory,training=False)
        self.assertEqual(again["team_identity_sha256"],cache["team_identity_sha256"])

    def test_invalid_or_incomplete_source_identity_audits_are_rejected(self):
        path = self.directory.parent/"stints_audit.parquet"
        invalid = []
        missing = self.frame.iloc[:-1].copy()
        invalid.append(missing)
        duplicated = self.frame.copy(); duplicated.loc[3,"row_index"]=2
        invalid.append(duplicated)
        equal = self.frame.copy(); equal.loc[0,"away_team_id"]=100
        invalid.append(equal)
        negative = self.frame.copy(); negative.loc[0,"home_team_id"]=-1
        invalid.append(negative)
        fractional = self.frame.astype(dict(home_team_id=float)); fractional.loc[0,"home_team_id"]=100.5
        invalid.append(fractional)
        text = self.frame.copy(); text["home_team_id"]=text.home_team_id.astype(str)
        invalid.append(text)
        for frame in invalid:
            with self.subTest(case=len(frame)),self.assertRaises(ValueError):
                frame.to_parquet(path,index=False)
                data.load_cache(self.directory)
        for vocabulary in ({"0100":1},{"100":0},{"100":1,"200":1},{"100":True}):
            with self.subTest(vocabulary=vocabulary),self.assertRaises(ValueError):
                data.validate_team_vocabulary(vocabulary)


if __name__ == "__main__":
    unittest.main()
