"""Selection and paired uncertainty use matched cohorts and the declared seeds."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_model_improvements import report
from experiments.stints_outcome_labels.metrics import score_metrics


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.points = np.array([[2, 0], [0, 2], [1, 1], [4, 2], [0, 1]], np.float32)
        self.outcome = np.array([1., 0., .5, 1., 0.], np.float32)
        self.games = np.array(["g1", "g1", "g2", "g3", "g3"])
        self.stints = np.array(["a", "b", "a", "a", "b"])

    def write_run(self, experiment, seed, *, stage="regularization", dev=.7, test=.7,
                  include_test=True, reverse=False, parent=None):
        directory = self.root / "chronological" / experiment / f"seed_{seed}"
        directory.mkdir(parents=True)
        variant = "mlp" if stage == "regularization" else "mlp_context" if stage == "context" else "additive"
        config = dict(experiment_name=experiment, stage=stage, variant=variant, seed=seed,
            split_policy="chronological", data_dir="/fixed-source", split_manifest_id=None,
            initial_weight_sha256=f"seed-{seed}" if stage == "regularization" else f"{variant}-{seed}",
            checkpoint_metric="val_outcome_bce", parent_experiment=parent)
        metrics = dict(best_epoch=2, epochs_completed=3, training_seconds=.2,
                       split_policy="chronological", test_evaluated=include_test)
        for partition in ("train", "dev", "test"):
            if partition == "test" and not include_test:
                continue
            value = (dev if partition == "dev" else test) + (seed - 43) * .002
            score = np.where(self.outcome == 1, value, np.where(self.outcome == 0, 1-value, .5))
            baseline = np.full(len(score), .55)
            metrics[partition] = dict(metrics=score_metrics(self.points, score),
                baseline=score_metrics(self.points, baseline), calibration=[], duration_buckets={})
            order = np.arange(len(score))[::-1] if reverse else np.arange(len(score))
            np.savez(directory / f"{partition}_predictions.npz", score=score[order, None],
                points=self.points[order], outcome=self.outcome[order, None],
                minutes=np.arange(1, 6, dtype=np.float32)[order, None],
                game_ids=np.char.add(partition + "-", self.games)[order], stint_ids=self.stints[order])
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "metrics.json").write_text(json.dumps(metrics))
        return directory

    def batch(self, *, include_test=True):
        for seed in (42, 43, 44):
            self.write_run("baseline", seed, dev=.6, test=.8, include_test=include_test)
            self.write_run("low_l2", seed, dev=.8, test=.7, reverse=True, include_test=include_test)
            self.write_run("context_embeddings", seed, stage="context", parent="low_l2", dev=.9, test=.6,
                           include_test=include_test)
            self.write_run("additive", seed, stage="additive", dev=.65, test=.85,
                           include_test=include_test)
            self.write_run("additive_context", seed, stage="additive", dev=.75, test=.75,
                           include_test=include_test)

    def test_mean_dev_selection_ignores_reversed_test_ranking_and_produces_reports(self):
        self.batch()
        result = report.run(self.root, bootstrap_repeats=80)
        self.assertEqual(result["run_count"], 15)
        self.assertEqual(result["test_evaluated_runs"], 15)
        self.assertEqual(result["winners"][0]["experiment_name"], "context_embeddings")
        self.assertEqual([row["experiment_name"] for row in result["stage_winners"]],
                         ["low_l2", "context_embeddings", "additive_context"])
        summary = json.loads(Path(result["confidence_intervals"]).read_text())
        context = next(row for row in summary["comparisons"]
                       if row["experiment_name"] == "context_embeddings" and row["baseline"] == "baseline")
        # The context winner is worse on test but remains the dev-selected winner.
        self.assertGreater(context["paired_test"]["outcome_bce"]["delta"], 0)
        pairs = {(row["baseline"], row["experiment_name"]) for row in summary["comparisons"]}
        self.assertIn(("low_l2", "context_embeddings"), pairs)
        self.assertIn(("additive", "additive_context"), pairs)
        self.assertGreater(Path(result["overview"]).stat().st_size, 10000)
        text = Path(result["results"]).read_text()
        self.assertIn("not literal outright-win probabilities", text)
        self.assertIn("not ensemble predictions", text)
        self.assertIn("deterministic controls", text)

    def test_game_bootstrap_is_paired_reordering_invariant_and_deterministic(self):
        before, after = {}, {}
        for seed in (42, 43, 44):
            before[seed] = self.write_run("baseline", seed, test=.6)
            after[seed] = self.write_run("low_l2", seed, test=.8, reverse=True)
        first = report.paired_game_bootstrap(before, after, repeats=200, seed=9)
        second = report.paired_game_bootstrap(before, after, repeats=200, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(first["games"], 3)
        self.assertEqual(first["examples"], 5)
        self.assertEqual(first["non_tied_examples"], 4)
        # A bootstrap draw containing only the tied game has zero change.
        self.assertLess(first["outcome_bce"]["delta"], 0)
        self.assertLessEqual(first["outcome_bce"]["ci95"][1], 0)
        self.assertEqual(first["non_tie_accuracy"]["delta"], 0)
        self.assertAlmostEqual(first["outcome_bce"]["delta"],
                               np.mean([row["outcome_bce_delta"] for row in first["per_seed"]]))

    def test_changed_labels_or_identity_are_rejected_before_pairing(self):
        before = {42: self.write_run("baseline", 42)}
        after = {42: self.write_run("low_l2", 42)}
        path = after[42] / "test_predictions.npz"
        with np.load(path) as archive:
            values = {key: archive[key] for key in archive.files}
        values["points"] = values["points"].copy()
        values["points"][0, 0] += 1  # preserves its outcome, changes observed count.
        np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, "points differ"):
            report.paired_game_bootstrap(before, after, repeats=20)
        values["points"] = self.points.copy()
        values["game_ids"][0] = "different-game"
        np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, "identities differ"):
            report.paired_game_bootstrap(before, after, repeats=20)

    def test_partial_seeds_are_not_eligible_and_missing_tests_remain_pending(self):
        for seed in (42, 43, 44):
            self.write_run("baseline", seed, include_test=False)
        self.write_run("low_l2", 42, dev=.99, include_test=False)
        result = report.run(self.root, bootstrap_repeats=20)
        self.assertEqual(result["winners"][0]["experiment_name"], "baseline")
        self.assertEqual(result["test_evaluated_runs"], 0)
        text = Path(result["results"]).read_text()
        self.assertIn("Test coverage is incomplete", text)
        self.assertIn("Pending", text)

    def test_matched_initializations_and_cohort_are_validated(self):
        self.batch(include_test=False)
        path = self.root / "chronological/low_l2/seed_42/config.json"
        config = json.loads(path.read_text())
        config["initial_weight_sha256"] = "wrong"
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "initializations differ"):
            report.run(self.root, bootstrap_repeats=10)

    def test_diagnostic_summary_reports_actual_dev_masking_changes(self):
        self.batch(include_test=False)
        directory = self.root / "chronological/low_l2/seed_42"
        record = dict(median_norm=.05, initial_median_norm=.08, median_displacement=.04,
            original_dev={"outcome_bce": .5}, masked_dev={"metrics": {"outcome_bce": .51}},
            shuffled_dev=[{"metrics": {"outcome_bce": .52}}])
        (directory / "embedding_diagnostics.json").write_text(json.dumps(record))
        result = report.run(self.root, bootstrap_repeats=10)
        text = Path(result["results"]).read_text()
        self.assertIn("Identity-vector diagnostics", text)
        summary = json.loads(Path(result["confidence_intervals"]).read_text())
        group = next(row for row in summary["groups"] if row["experiment_name"] == "low_l2")
        self.assertAlmostEqual(group["embedding_diagnostics"]["masked_dev_bce_delta_mean"], .01)


if __name__ == "__main__":
    unittest.main()
