"""Exercise real fitting/saving plus held-out isolation on small prepared data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd

from experiments.stints_outcome_labels import train
from experiments.stints_shared_mlp.tests import test_training as source_fixture


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = source_fixture.TrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.data = self.fixture.data
        # Keep the small fixture's identities/labels but make all durations >=60s.
        counts = {}
        for name in ("train", "dev", "test"):
            path = self.data / f"{name}.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["duration_seconds"] = np.maximum(arrays["duration_seconds"], 60.)
            np.savez(path, **arrays)
            audit_path = self.data / f"{name}_audit.parquet"
            audit = pd.read_parquet(audit_path)
            audit["duration_seconds"] = arrays["duration_seconds"]
            audit.to_parquet(audit_path, index=False)
            counts[name] = {"examples": len(audit)}
        summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
            filter_applies_to=["train", "dev", "test"], source_stints=11, retained_stints=10,
            excluded_stints=1, counts=counts)
        train.write_json(self.data / "summary.json", summary)
        self.config = dict(epochs=1, batch_size=2, patience=2, threads=1,
            model_config=dict(feature_count=3, player_embedding_dim=2, encoder_hidden_dim=6,
                pooled_dim=4, scorer_hidden_dim=5, embedding_l2=.001))

    def tearDown(self):
        keras.backend.clear_session()

    def test_both_targets_share_initialization_select_common_metric_and_freeze_test(self):
        original_load, original_read = np.load, pd.read_parquet
        hashes = []

        def guarded_load(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                self.assertNotEqual(Path(path).name, "test.npz")
            return original_load(path, *args, **kwargs)

        def guarded_read(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertLessEqual(set(kwargs.get("columns", [])),
                                    {"game_id", "stint_id", "game_date", "array_index", "split"})
                self.assertIsNotNone(kwargs.get("columns"))
            return original_read(path, *args, **kwargs)

        for kind in ("soft", "outcome"):
            output = self.fixture.root / f"classifier_{kind}"
            with patch.object(np, "load", side_effect=guarded_load), patch.object(pd, "read_parquet", side_effect=guarded_read):
                result = train.run(self.data, output, self.config | dict(label_kind=kind))
            self.assertFalse(result["test_evaluated"])
            config = train.read_json(output / "config.json")
            hashes.append(config["initial_weight_sha256"])
            self.assertEqual(config["checkpoint_metric"], "val_outcome_bce")
            checkpoint = train.read_json(output / "best_checkpoint.json")
            self.assertAlmostEqual(checkpoint["val_outcome_bce"], result["dev"]["metrics"]["outcome_bce"], places=5)
            self.assertTrue((output / "initial_embeddings.npy").is_file())
            before = (output / "best.keras").read_bytes()
            evaluated = train.evaluate(output)
            self.assertEqual(evaluated["metrics"]["examples"], 2)
            self.assertEqual(before, (output / "best.keras").read_bytes())
        self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
