"""Duration retraining comparisons must use identical held-out identities."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_shared_mlp.compare_duration import run
from experiments.stints_shared_mlp.metrics import point_metrics


class DurationComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root, self.reference = self.base / "retained", self.base / "all"
        self.root.mkdir()
        self.reference.mkdir()
        self.target = np.array([[0., 0.], [4., 1.], [1., 3.], [2., 2.]], np.float32)
        self.minutes = np.array([[.2], [1.], [2.], [1.5]], np.float32)
        self.before = np.array([[100., 100.], [2., 2.], [2., 2.], [2., 2.]], np.float32)
        self.games = np.array(["g0", "g1", "g2", "g3"])
        self.stints = np.array(["s0", "s1", "s2", "s3"])

    def tearDown(self):
        self.temporary.cleanup()

    def make_run(self, loss="duration_huber", *, dev_offset=0., test_offset=None):
        retained = np.array([3, 1, 2])  # Deliberately differs from reference order.
        old, new = self.reference / "chronological" / loss, self.root / "chronological" / loss
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        for directory in (old, new):
            config = dict(loss_name=loss, split_policy="chronological", seed=42,
                          baseline_rates_per_minute=[2.1, 2.], model_config=dict(player_embedding_dim=8))
            (directory / "config.json").write_text(json.dumps(config))
        saved = {}
        for partition, offset in (("dev", dev_offset), ("test", test_offset)):
            if offset is None:
                continue
            prediction = self.target[retained].copy()
            prediction[:, 0] += offset
            for directory, indices, values in ((old, np.arange(4), self.before), (new, retained, prediction)):
                np.savez(directory / f"{partition}_predictions.npz", prediction=values, target=self.target[indices],
                         minutes=self.minutes[indices], game_ids=self.games[indices], stint_ids=self.stints[indices])
            saved[partition] = dict(metrics=point_metrics(self.target[retained], prediction))
        (new / "metrics.json").write_text(json.dumps(saved))
        return old, new

    def modify_archive(self, path, **changes):
        with np.load(path, allow_pickle=False) as archive:
            values = {name: archive[name] for name in archive.files}
        values.update(changes)
        np.savez(path, **values)

    def test_aligns_identities_and_recomputes_reference_on_retained_rows(self):
        self.make_run(test_offset=1.)
        result = run(self.root, self.reference)
        self.assertEqual(result["comparison_count"], 2)
        dev = result["comparisons"][0]
        expected = point_metrics(self.target[1:], self.before[1:])
        self.assertAlmostEqual(dev["before"]["joint_mse"], expected["joint_mse"])
        self.assertEqual(dev["retrained"]["joint_mse"], 0.)
        self.assertEqual(dev["non_tied_examples"], 2)
        self.assertEqual(dev["tied_examples"], 1)
        self.assertEqual(dev["before"]["non_tied_direction_accuracy"], 0.)
        self.assertEqual(dev["retrained"]["non_tied_direction_accuracy"], 1.)
        self.assertEqual(dev["constant_rate_baseline"]["non_tied_direction_accuracy"], .5)
        self.assertEqual(dev["reference_excluded_examples"], 1)
        self.assertTrue(Path(result["json"]).is_file())
        markdown = Path(result["results"]).read_text()
        for text in ("exactly the same", "dev joint MSE only", "not an embedding ablation", "non-tied", "single-seed"):
            self.assertIn(text, markdown)

    def test_loss_selection_uses_dev_even_when_test_order_is_reversed(self):
        self.make_run("duration_huber", dev_offset=0., test_offset=5.)
        self.make_run("poisson", dev_offset=1., test_offset=0.)
        result = run(self.root, self.reference)
        self.assertEqual(result["winners"][0]["loss_name"], "duration_huber")

    def test_rejects_changed_labels_for_identical_identities(self):
        _, new = self.make_run()
        target = self.target[[3, 1, 2]].copy()
        target[0, 0] += 1
        self.modify_archive(new / "dev_predictions.npz", target=target)
        with self.assertRaisesRegex(ValueError, "different point targets"):
            run(self.root, self.reference)

    def test_rejects_duration_below_cutoff_and_missing_eligible_rows(self):
        _, new = self.make_run()
        original = self.minutes[[3, 1, 2]].copy()
        changed = original.copy()
        changed[0] = .9
        self.modify_archive(new / "dev_predictions.npz", minutes=changed)
        with self.assertRaisesRegex(ValueError, "below duration cutoff"):
            run(self.root, self.reference)
        with np.load(new / "dev_predictions.npz") as archive:
            smaller = {name: archive[name][1:] for name in archive.files}
        smaller["minutes"] = original[1:]
        np.savez(new / "dev_predictions.npz", **smaller)
        with self.assertRaisesRegex(ValueError, "exactly equal all eligible"):
            run(self.root, self.reference)

    def test_duplicate_reference_identities_are_rejected(self):
        old, _ = self.make_run()
        self.modify_archive(old / "dev_predictions.npz", game_ids=np.array(["g1", "g1", "g2", "g3"]),
                            stint_ids=np.array(["s1", "s1", "s2", "s3"]))
        with self.assertRaisesRegex(ValueError, "duplicate game/stint"):
            run(self.root, self.reference)

    def test_cutoff_uses_source_precision_when_audit_is_available(self):
        old, new = self.make_run()
        for directory, indices in ((old, np.arange(4)), (new, np.array([3, 1, 2]))):
            source = directory / "data"
            source.mkdir()
            seconds = self.minutes[indices, 0].astype(np.float64) * 60.
            seconds[np.asarray(indices) == 1] = 59.999999
            pd.DataFrame(dict(game_id=self.games[indices], stint_id=self.stints[indices],
                              duration_seconds=seconds)).to_parquet(source / "dev_audit.parquet", index=False)
            path = directory / "config.json"
            config = json.loads(path.read_text())
            config["data_dir"] = str(source)
            path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "below duration cutoff"):
            run(self.root, self.reference)

    def test_pending_test_is_reported_without_requiring_test_predictions(self):
        self.make_run()
        result = run(self.root, self.reference)
        self.assertEqual(result["test_comparison_count"], 0)
        self.assertIn("Test evaluation is pending", Path(result["results"]).read_text())


if __name__ == "__main__":
    unittest.main()
