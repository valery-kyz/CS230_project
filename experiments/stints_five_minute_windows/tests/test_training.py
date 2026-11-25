"""Exercise worker reuse and prove smoke training cannot load test labels."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_five_minute_windows.train import run


class TrainingTests(unittest.TestCase):
    def test_smoke_fits_and_reloads_two_models_without_reading_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            rng = np.random.default_rng(5)
            np.save(data / "profiles.npy", rng.normal(size=(12, 3)).astype(np.float32))
            for split, game in (("train", "001"), ("dev", "002")):
                starts = np.arange(44, dtype=np.int32) * 600
                np.savez(data / f"{split}.npz",
                         home_indices=np.array([[0, 1, 2, 3, 4]] * 44, np.int32),
                         away_indices=np.array([[5, 6, 7, 8, 9]] * 44, np.int32),
                         context=np.column_stack([np.zeros(44), starts / 28800]).astype(np.float32),
                         margin=(np.arange(44) % 7 - 3).astype(np.float32), game_ids=np.array([game] * 44),
                         start_tenths=starts, end_tenths=starts + 3000)
            # Hashing an opaque test artifact for provenance is allowed. Trying
            # to load its labels would fail, proving the smoke path never does.
            (data / "test.npz").write_bytes(b"test labels deliberately unavailable")
            for name, content in {
                "feature_manifest.json": {"feature_names": ["a", "b", "c"]},
                "preprocessing.json": {}, "split_manifest.json": {}, "build_report.json": {},
            }.items():
                (data / name).write_text(json.dumps(content))
            output = root / "run"
            result = run(data, output, variants=("linear", "attention"), workers=1,
                         settings=dict(epochs=2, patience=2, threads=1, batch_size=32), smoke=True)
            self.assertFalse(result["test_evaluated"])
            self.assertEqual(len(result["models"]), 2)
            for name in ("linear", "attention"):
                self.assertTrue((output / name / "best.keras").exists())
                self.assertFalse((output / name / "test_predictions.npz").exists())
                self.assertTrue(np.isfinite(result["models"][("linear", "attention").index(name)]["dev"]["mse"]))
            np.testing.assert_array_equal(np.load(output / "linear/training_order.npy"),
                                          np.load(output / "attention/training_order.npy"))


if __name__ == "__main__":
    unittest.main()
