import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.stints_embedding_only.tests import test_data as fixtures
from experiments.stints_point_auxiliary import train
from experiments.stints_point_auxiliary.tests.test_objective import MODEL


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.DataTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.directory = self.fixture.directory
        order = np.random.default_rng(43).permutation(9)
        retained = np.array([0, 2, 3, 5, 6, 8])
        sources = order[retained]
        digest = lambda x: hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()
        self.fixture.summary.update(split_policy="random_stint_once_subset", source_stints=9, excluded_stints=3,
            shuffle_once=True, training_order="fixed", split_seed=43,
            parent_counts={name: {"examples": 3} for name in ("train", "dev", "test")},
            parent_split_manifest_id=digest(order), split_manifest_id=digest(sources))
        self.fixture.write_summary()
        names = np.array(["train", "dev", "test"])
        for index, name in enumerate(names):
            audit = self.fixture.read_audit(name)
            src = sources[index*2:index*2+2]
            audit["source_row_index"] = src
            audit["source_split"] = names[src//3]
            audit["source_array_index"] = src%3
            audit["shuffled_row_index"] = retained[index*2:index*2+2]
            self.fixture.write_audit(name, audit)

    def tearDown(self):
        keras.backend.clear_session()

    def test_all_targets_fit_freeze_restore_without_statistics_or_test_labels(self):
        original_load, original_read = np.load, pd.read_parquet
        hashes, full_hashes = set(), set()

        def no_fixed_tensors(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                self.assertNotIn(Path(path).name, {"train.npz", "dev.npz", "test.npz"})
            return original_load(path, *args, **kwargs)

        def no_test_labels(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertIsNotNone(kwargs.get("columns"))
                self.assertLessEqual(set(kwargs["columns"]), {"game_id", "stint_id", "game_date", "array_index", "split",
                    "source_row_index", "source_array_index", "source_split", "shuffled_row_index"})
            return original_read(path, *args, **kwargs)

        with patch.object(np, "load", side_effect=no_fixed_tensors):
            with patch.object(pd, "read_parquet", side_effect=no_test_labels):
                cache = train.load_cache(self.directory)
                for mode in ("baseline", "home", "away", "combined"):
                    temporary = tempfile.TemporaryDirectory()
                    self.addCleanup(temporary.cleanup)
                    output = Path(temporary.name) / mode
                    config = dict(auxiliary_target=mode, alpha=0. if mode == "baseline" else .1,
                                  epochs=1, batch_size=1, threads=1, model_config=MODEL)
                    result = train.run(self.directory, output, config, cache=cache)
                    saved = train.base.read_json(output / "config.json")
                    hashes.add(saved["initial_weight_sha256"])
                    full_hashes.add(saved["initial_multitask_sha256"])
                    self.assertFalse(result["test_evaluated"])
                    self.assertFalse(saved["uses_fixed_player_statistics"])
                    checkpoint = train.base.read_json(output / "best_checkpoint.json")
                    self.assertAlmostEqual(checkpoint["val_outcome_bce"], result["dev"]["metrics"]["outcome_bce"], places=5)
            self.assertEqual(len(hashes), 1)
            self.assertEqual(len(full_hashes), 1)
            frozen = {name: (output/name).read_bytes() for name in ("best.keras", "best_multitask.keras")}
            test_cache = train.load_cache(self.directory, training=False)
            result = train.evaluate(output, cache=test_cache)
            self.assertEqual(result["metrics"]["examples"], 2)
            for name, content in frozen.items():
                self.assertEqual(content, (output/name).read_bytes())
            point_model = keras.models.load_model(output/"best_multitask.keras")
            score_model = keras.models.load_model(output/"best.keras")
            features = test_cache["splits"]["test"].features
            np.testing.assert_allclose(point_model(features)["outcome"], score_model(features), rtol=1e-6)

    def test_chronological_data_and_invalid_auxiliary_configs_are_rejected(self):
        self.fixture.summary["split_policy"] = "chronological"
        self.fixture.write_summary()
        with self.assertRaisesRegex(ValueError, "shuffled"):
            train.load_cache(self.directory)
        for values in (dict(auxiliary_target="home", alpha=0), dict(alpha=.1), dict(alpha=-1),
                       dict(auxiliary_target="combined", alpha=float("nan")), dict(alpha=True)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                train.validate_config(values)


if __name__ == "__main__":
    unittest.main()
