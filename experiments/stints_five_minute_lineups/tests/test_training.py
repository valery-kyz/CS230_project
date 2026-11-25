"""Actual-lineup training keeps test labels outside checkpoint selection."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_five_minute_lineups.train import run
from experiments.stints_five_minute_lineups.report import paired_comparison, write_report
from experiments.stints_five_minute_windows.metrics import regression_metrics


def write_fixture(root):
    root.mkdir()
    random = np.random.default_rng(5)
    np.save(root/"profiles.npy", random.normal(size=(12, 3)).astype(np.float32))
    home, away, games, begin, finish = [], [], [], [], []
    for game in ("001", "002", "003"):
        home.extend([[0,1,2,3,4], [0,1,2,3,10]])
        away.extend([[5,6,7,8,9]]*2)
        games.extend([game]*2); begin.extend([0,1500]); finish.extend([1500,28800])
    np.savez(root/"segments.npz", home_indices=np.array(home, np.int32), away_indices=np.array(away, np.int32),
             game_ids=np.array(games), start_tenths=np.array(begin, np.int32), end_tenths=np.array(finish, np.int32))
    for number, (split, game) in enumerate((("train", "001"), ("dev", "002"), ("test", "003"))):
        starts = np.arange(44, dtype=np.int32)*600
        indices = np.zeros((44, 2), np.int32)
        weights = np.zeros((44, 2), np.float32)
        for i, start in enumerate(starts):
            overlap = np.maximum(0, np.minimum([1500,28800], start+3000)-np.maximum([0,1500], start))
            active = np.flatnonzero(overlap > 0)
            indices[i,:len(active)] = number*2+active
            weights[i,:len(active)] = overlap[active]/3000.
        np.savez(root/f"{split}.npz", segment_indices=indices, duration_weights=weights,
                 context=np.column_stack([np.zeros(44), starts/28800.]).astype(np.float32),
                 margin=(np.arange(44)%7-3).astype(np.float32), game_ids=np.array([game]*44),
                 start_tenths=starts, end_tenths=starts+3000)
    for name, content in {"feature_manifest.json": {"feature_names": ["a","b","c"]},
                          "preprocessing.json": {}, "split_manifest.json": {}, "build_report.json": {}}.items():
        (root/name).write_text(json.dumps(content))


class TrainingTests(unittest.TestCase):
    def test_two_smoke_models_reuse_worker_without_reading_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); data = base/"data"
            write_fixture(data)
            # Byte hashing for provenance is allowed; parsing this as labels
            # would fail. The smoke path must never attempt that parsing.
            (data/"test.npz").write_bytes(b"test labels deliberately unavailable")
            output = base/"run"
            result = run(data, output, variants=("linear", "attention"), workers=1,
                         settings=dict(epochs=2, patience=2, threads=1, batch_size=16), smoke=True)
            self.assertFalse(result["test_evaluated"])
            self.assertEqual(len(result["models"]), 2)
            self.assertEqual(result["task"], "conditional_on_observed_rotations")
            for row in result["models"]:
                folder = output/row["variant"]
                self.assertTrue((folder/"best.keras").exists())
                self.assertFalse((folder/"test_predictions.npz").exists())
                self.assertTrue(np.isfinite(row["dev"]["mse"]))
            np.testing.assert_array_equal(np.load(output/"linear/training_order.npy"),
                                          np.load(output/"attention/training_order.npy"))

    def test_paired_comparison_requires_the_same_windows_and_targets(self):
        values = dict(target=np.array([1.,2.,3.,4.]), predictions=np.array([1.,2.,3.,4.]),
                      game_ids=np.array(["a","a","b","b"]),
                      start_tenths=np.array([0,600,0,600]), end_tenths=np.array([3000,3600,3000,3600]))
        previous = dict(values, predictions=np.zeros(4))
        result = paired_comparison(values, previous, replicates=20, seed=1)
        self.assertEqual(result["corrected_mse"], 0.)
        self.assertEqual(result["mse_improvement"], 7.5)
        self.assertEqual(result["games"], 2)
        with self.assertRaisesRegex(ValueError, "target"):
            paired_comparison(values, dict(previous,target=np.array([0.,2.,3.,4.])))

    def test_report_preserves_frozen_metrics_and_names_the_conditional_task(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output=root/"corrected"; parent=root/"parent"
            folder=output/"linear"; old=parent/"linear"
            folder.mkdir(parents=True); old.mkdir(parents=True)
            values=dict(target=np.array([1.,-1.,2.,-2.]), predictions=np.array([.5,-.5,1.,-1.]),
                        game_ids=np.array(["a","a","b","b"]),
                        start_tenths=np.array([0,600,0,600]), end_tenths=np.array([3000,3600,3000,3600]))
            measured=regression_metrics(values["predictions"],values["target"],values["game_ids"],constant=0.)
            record=dict(variant="linear",best_epoch=1,parameter_count=7,train=measured,dev=measured)
            (folder/"metrics.json").write_text(json.dumps(record))
            frozen=(folder/"metrics.json").read_bytes()
            (folder/"test_metrics.json").write_text(json.dumps(measured))
            (folder/"config.json").write_text(json.dumps({"settings":{"seed":7}}))
            (folder/"history.csv").write_text("epoch,mse,val_mse\n0,1.0,1.2\n")
            np.savez(folder/"test_predictions.npz",**values)
            np.savez(old/"test_predictions.npz",**dict(values,predictions=np.zeros(4)))
            result=write_report(output,parent_output=parent)
            self.assertEqual(result["task"],"conditional_on_observed_rotations")
            self.assertEqual((folder/"metrics.json").read_bytes(),frozen)
            self.assertFalse(result["test_inference_performed"])
            self.assertTrue(result["models"][0]["start_only_comparison"]["window_ids_and_targets_identical"])
            text=(output/"RESULTS.md").read_text()
            self.assertIn("conditional on observed lineups and durations",text)
            self.assertIn("advance prediction would require planned or predicted rotations",text)
            self.assertTrue((output/"learning_curves.png").exists())


if __name__ == "__main__":
    unittest.main()
