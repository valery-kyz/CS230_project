"""Reports rank common dev outcomes and verify matching evaluation cohorts."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_outcome_labels import report


def metrics(points, score):
    outcome = np.where(points[:, 0] > points[:, 1], 1., np.where(points[:, 0] == points[:, 1], .5, 0.))
    difference = outcome - score
    non_tied = outcome != .5
    return dict(examples=len(points), outcome_bce=float(np.mean(-outcome * np.log(score) - (1-outcome) * np.log1p(-score))),
                score_mse=float(np.mean(difference ** 2)), bias=float(-difference.mean()),
                non_tied_examples=int(non_tied.sum()), tied_examples=int((~non_tied).sum()),
                non_tie_accuracy=float(np.mean(np.sign(score[non_tied] - .5) == np.sign(outcome[non_tied] - .5))),
                mean_score=float(score.mean()), observed_mean_credit=float(outcome.mean()))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.points = np.array([[3, 1], [0, 2], [2, 2]], np.float32)
        self.outcome = np.array([[1], [0], [.5]], np.float32)

    def write_run(self, policy, kind, *, include_test=True):
        directory = self.root / policy / kind
        directory.mkdir(parents=True)
        split_policy = "chronological" if policy == "chronological" else "random_stint_once_subset"
        config = dict(label_kind=kind, split_policy=split_policy, seed=42,
                      data_dir=f"/same-data/{policy}", initial_weight_sha256=f"matching-{policy}",
                      split_manifest_id=None if policy == "chronological" else "a" * 64,
                      checkpoint_metric="val_outcome_bce")
        record = dict(label_kind=kind, split_policy=split_policy, best_epoch=2,
                      epochs_completed=3, training_seconds=1.2, test_evaluated=include_test)
        for partition in ("train", "dev", "test"):
            if partition == "test" and not include_test:
                continue
            # Outcome labels win on dev while soft labels win on test.
            probability = (.8 if kind == "outcome" else .6) if partition == "dev" else (.85 if kind == "soft" else .55)
            score = np.array([probability, 1-probability, .5])
            baseline = np.full(3, .5)
            record[partition] = dict(metrics=metrics(self.points, score), baseline=metrics(self.points, baseline),
                                     calibration=[dict(count=1, mean_prediction=float(p), observed_credit=float(y),
                                                       lower=max(0., float(p)-.05), upper=min(1., float(p)+.05))
                                                  for p, y in zip(score, self.outcome[:, 0])], duration_buckets={})
            np.savez(directory / f"{partition}_predictions.npz", score=score[:, None], points=self.points,
                     outcome=self.outcome, minutes=np.array([[1.], [2.], [3.]], np.float32),
                     game_ids=np.array([f"{partition}-{index}" for index in range(3)]),
                     stint_ids=np.array(["s1", "s1", "s1"]))
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "metrics.json").write_text(json.dumps(record))
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "outcome_bce", "val_outcome_bce", "non_tie_accuracy", "val_non_tie_accuracy"])
            writer.writeheader()
            for epoch in range(3):
                writer.writerow(dict(epoch=epoch, outcome_bce=.7-epoch*.03, val_outcome_bce=.69-epoch*.01,
                                     non_tie_accuracy=.5+epoch*.01, val_non_tie_accuracy=.5+epoch*.005))
        return directory

    def all_runs(self, *, include_test=True):
        return [self.write_run(policy, kind, include_test=include_test)
                for policy in ("chronological", "shuffled") for kind in report.LABEL_KINDS]

    def test_four_run_report_selects_common_dev_bce_despite_reversed_test_ranking(self):
        self.all_runs()
        result = report.run(self.root)
        self.assertEqual(result["run_count"], 4)
        self.assertEqual(result["test_evaluated_runs"], 4)
        self.assertEqual([row["label_kind"] for row in result["winners"]], ["outcome", "outcome"])
        text = Path(result["results"]).read_text()
        self.assertIn("0.5 P(tie)", text)
        self.assertIn("Test results describe already-frozen checkpoints", text)
        for key in ("learning_curves", "calibration"):
            self.assertGreater(Path(result[key]).stat().st_size, 10000)
        with Path(result["comparison"]).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4 * 3 * 2)
        self.assertEqual({row["predictor"] for row in rows}, {"model", "constant_training_credit"})

    def test_dev_only_and_partial_test_availability_is_explicit(self):
        directories = self.all_runs(include_test=False)
        result = report.run(self.root)
        self.assertEqual(result["test_evaluated_runs"], 0)
        self.assertIn("Test evaluation is pending", Path(result["results"]).read_text())
        # A single frozen evaluation may arrive before the others; report it honestly.
        source = self.root / "chronological" / "soft"
        data = json.loads((source / "metrics.json").read_text())
        data["test"] = data["dev"]
        (source / "metrics.json").write_text(json.dumps(data))
        with np.load(source / "dev_predictions.npz") as old:
            np.savez(source / "test_predictions.npz", **{key: old[key] for key in old.files})
        result = report.run(self.root)
        self.assertEqual(result["test_evaluated_runs"], 1)
        self.assertIn("Test is available for 1 of 4", Path(result["results"]).read_text())

    def test_changed_baseline_or_initial_weights_are_rejected(self):
        directories = self.all_runs()
        path = directories[1] / "metrics.json"
        original = path.read_text()
        record = json.loads(original)
        record["dev"]["baseline"]["outcome_bce"] += .01
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "baseline differs"):
            report.run(self.root)
        path.write_text(original)
        path = directories[1] / "config.json"
        config = json.loads(path.read_text())
        config["initial_weight_sha256"] = "different initialization"
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "initial_weight_sha256"):
            report.run(self.root)

    def test_mismatched_stint_identity_or_target_is_rejected(self):
        directories = self.all_runs()
        path = directories[1] / "dev_predictions.npz"
        with np.load(path) as old:
            values = {key: old[key] for key in old.files}
        values["game_ids"] = np.array(["different-game", "dev-1", "dev-2"])
        np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, "cohort identities"):
            report.run(self.root)
        values["game_ids"] = np.array(["dev-0", "dev-1", "dev-2"])
        values["points"] = values["points"].copy()
        values["points"][0, 0] += 1
        np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, "cohort identities"):
            report.run(self.root)

    def test_empty_root_emits_no_report(self):
        with self.assertRaisesRegex(ValueError, "No completed"):
            report.run(self.root)
        self.assertFalse((self.root / "RESULTS.md").exists())


if __name__ == "__main__":
    unittest.main()
