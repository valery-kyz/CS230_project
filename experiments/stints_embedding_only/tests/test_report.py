"""Dev-only selection, input provenance and matched reference comparisons."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stints_embedding_only import report
from experiments.stints_outcome_labels.metrics import score_metrics


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "new"
        self.reference = Path(temporary.name) / "reference"
        self.root.mkdir()
        self.reference.mkdir()
        self.points = np.array([[2, 0], [0, 2], [1, 1], [4, 2], [0, 1]], np.float32)
        self.outcome = np.array([1., 0., .5, 1., 0.], np.float32)
        self.games = np.array(["g1", "g1", "g2", "g3", "g3"])
        self.stints = np.array(["a", "b", "a", "a", "b"])

    def write_run(self, experiment, seed, *, reference=False, dev=.7, test=.7,
                  include_test=True, reverse=False):
        context = "context" in experiment
        stage = "context" if context else "regularization"
        variant = "embedding_context" if context else "embedding_only"
        if reference:
            variant = "mlp_context" if context else "mlp"
            if experiment.startswith("additive"):
                stage, variant = "additive", "additive"
        root = self.reference if reference else self.root
        directory = root / "chronological" / experiment / f"seed_{seed}"
        directory.mkdir(parents=True)
        config = dict(experiment_name=experiment, stage=stage, variant=variant, seed=seed,
            split_policy="chronological", data_dir="/fixed-source", split_manifest_id=None,
            initial_weight_sha256=f"{variant}-{seed}", checkpoint_metric="val_outcome_bce",
            parent_experiment=None)
        if not reference:
            config.update(uses_fixed_player_statistics=False,
                feature_timing="not_applicable_no_player_statistics",
                model_config={"embedding_l2": 0 if experiment.endswith("no_l2") else 1e-6},
                model_input_names=["home_ids", "away_ids", "minutes"] + (["context"] if context else []))
        metrics = dict(best_epoch=2, epochs_completed=3, training_seconds=.2,
                       split_policy="chronological", test_evaluated=include_test)
        for partition in ("train", "dev", "test"):
            if partition == "test" and not include_test:
                continue
            value = (dev if partition == "dev" else test) + (seed - 43) * .002
            score = np.where(self.outcome == 1, value, np.where(self.outcome == 0, 1-value, .5))
            metrics[partition] = dict(metrics=score_metrics(self.points, score),
                baseline=score_metrics(self.points, np.full(len(score), .55)), calibration=[], duration_buckets={})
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
            # Larger values predict the observed outcomes more closely.
            self.write_run("embeddings", seed, dev=.6, test=.9, include_test=include_test)
            self.write_run("embeddings_no_l2", seed, dev=.8, test=.8,
                           reverse=True, include_test=include_test)
            self.write_run("embeddings_context", seed, dev=.9, test=.6, include_test=include_test)
            self.write_run("embeddings_context_no_l2", seed, dev=.7, test=.95, include_test=include_test)
            for name in report.REFERENCE_NAMES:
                self.write_run(name, seed, reference=True, dev=.75, test=.75,
                               reverse=True, include_test=include_test)

    @staticmethod
    def change_json(path, **changes):
        values = json.loads(path.read_text())
        values.update(changes)
        path.write_text(json.dumps(values))

    @staticmethod
    def change_predictions(path, mutate):
        with np.load(path) as archive:
            values = {name: archive[name] for name in archive.files}
        mutate(values)
        np.savez(path, **values)

    def test_dev_selection_ignores_test_ranking_and_generates_matched_reports(self):
        self.batch()
        result = report.run(self.root, self.reference, bootstrap_repeats=80)
        self.assertEqual(result["run_count"], 12)
        self.assertEqual(result["test_evaluated_runs"], 12)
        self.assertEqual(result["winners"][0]["experiment_name"], "embeddings_context")
        self.assertEqual([row["experiment_name"] for row in result["context_winners"]],
                         ["embeddings_no_l2", "embeddings_context"])
        pairs = {(row["reference"], row["candidate"]): row for row in result["reference_comparisons"]}
        self.assertEqual(set(pairs), {("baseline", "embeddings_no_l2"),
            ("additive", "embeddings_no_l2"), ("context_no_identity", "embeddings_context"),
            ("context_embeddings", "embeddings_context"), ("additive_context", "embeddings_context")})
        effect = pairs[("context_no_identity", "embeddings_context")]["paired_test"]
        self.assertGreater(effect["outcome_bce"]["delta"], 0)  # Worse test does not reverse selection.
        self.assertEqual(effect["examples"], 5)
        self.assertEqual(effect["games"], 3)
        self.assertEqual(effect["seeds"], [42, 43, 44])
        self.assertGreater(Path(result["overview"]).stat().st_size, 10000)
        text = Path(result["results"]).read_text()
        self.assertIn("not literal outright-win probability", text)
        self.assertIn("not ensemble predictions", text)
        self.assertIn("do not inherit that feature-timing lookahead", text)
        self.assertIn("no 507-feature statistics path or fallback", text)
        self.assertFalse(result["uses_fixed_player_statistics"])

    def test_incomplete_seed_group_is_ineligible_and_missing_test_is_pending(self):
        for seed in (42, 43, 44):
            self.write_run("embeddings", seed, include_test=False)
            for name in ("baseline", "additive", "context_no_identity"):
                self.write_run(name, seed, reference=True, include_test=False)
        self.write_run("embeddings_no_l2", 42, dev=.99, include_test=False)
        result = report.run(self.root, self.reference, bootstrap_repeats=20)
        self.assertEqual(result["winners"][0]["experiment_name"], "embeddings")
        incomplete = next(row for row in result["groups"] if row["experiment_name"] == "embeddings_no_l2")
        self.assertFalse(incomplete["complete"])
        self.assertEqual(result["test_evaluated_runs"], 0)
        self.assertTrue(all(row["status"] == "pending frozen test evaluations"
                            for row in result["reference_comparisons"]))
        self.assertIn("Test coverage is incomplete", Path(result["results"]).read_text())

    def test_statistics_inputs_and_provenance_are_rejected(self):
        directory = self.write_run("embeddings", 42)
        path = directory / "config.json"
        original = path.read_text()
        cases = [({"uses_fixed_player_statistics": True}, "statistics are excluded"),
                 ({"model_input_names": ["home_stats", "away_stats", "minutes"]}, "model_input_names"),
                 ({"model_config": {"feature_count": 507}}, "feature_count"),
                 ({"feature_timing": "same_season_final"}, "feature timing")]
        for changes, message in cases:
            with self.subTest(changes=changes):
                path.write_text(original)
                self.change_json(path, **changes)
                with self.assertRaisesRegex(ValueError, message):
                    report.run(self.root, None, bootstrap_repeats=10, expected_seeds=(42,))

    def test_l2_pairs_require_matching_initialization(self):
        self.write_run("embeddings", 42)
        directory = self.write_run("embeddings_no_l2", 42)
        self.change_json(directory / "config.json", initial_weight_sha256="different")
        with self.assertRaisesRegex(ValueError, "L2 variants must share initial weights"):
            report.run(self.root, None, bootstrap_repeats=10, expected_seeds=(42,))

    def test_reference_point_labels_and_identities_must_match_exactly(self):
        self.write_run("embeddings", 42)
        directory = self.write_run("baseline", 42, reference=True)
        path = directory / "test_predictions.npz"
        self.change_predictions(path, lambda values: values["points"].__setitem__((0, 0), 3))
        with self.assertRaisesRegex(ValueError, "points differ"):
            report.run(self.root, self.reference, bootstrap_repeats=10, expected_seeds=(42,))
        self.change_predictions(path, lambda values: values["points"].__setitem__((0, 0), 2))
        path = directory / "dev_predictions.npz"
        self.change_predictions(path, lambda values: values["game_ids"].__setitem__(0, "changed"))
        with self.assertRaisesRegex(ValueError, "identities differ"):
            report.run(self.root, self.reference, bootstrap_repeats=10, expected_seeds=(42,))

    def test_dev_diagnostics_are_aggregated_and_context_hashes_can_differ(self):
        self.batch(include_test=False)
        directory = self.root / "chronological/embeddings/seed_42"
        diagnostic = dict(median_norm=.2, initial_median_norm=.08, median_displacement=.15,
            original_dev={"outcome_bce": .5}, masked_dev={"metrics": {"outcome_bce": .52}},
            shuffled_dev=[{"metrics": {"outcome_bce": .53}}])
        (directory / "embedding_diagnostics.json").write_text(json.dumps(diagnostic))
        result = report.run(self.root, self.reference, bootstrap_repeats=10)
        group = next(row for row in result["groups"] if row["experiment_name"] == "embeddings")
        self.assertAlmostEqual(group["embedding_diagnostics"]["masked_dev_bce_delta_mean"], .02)
        self.assertAlmostEqual(group["embedding_diagnostics"]["shuffled_dev_bce_delta_mean"], .03)
        self.assertIn("Learned-vector diagnostics", Path(result["results"]).read_text())

    def test_duration_rounding_is_explicitly_opt_in_and_limited_to_one_float32_ulp(self):
        before = {42: self.write_run("baseline", 42, reference=True)}
        after = {42: self.write_run("embeddings", 42)}
        for partition in ("dev", "test"):
            path = after[42] / f"{partition}_predictions.npz"
            self.change_predictions(path, lambda values: values["minutes"].__setitem__(
                (0, 0), np.nextafter(values["minutes"][0, 0], np.float32(np.inf))))
        # The default shared behavior remains strict for the preceding studies.
        with self.assertRaisesRegex(ValueError, "minutes differ"):
            report.shared.paired_game_bootstrap(before, after, repeats=10)
        effect = report.shared.paired_game_bootstrap(before, after, repeats=10, allow_duration_rounding=True)
        self.assertEqual(effect["examples"], 5)
        result = report.run(self.root, self.reference, bootstrap_repeats=10, expected_seeds=(42,))
        self.assertEqual(result["reference_comparisons"][0]["status"], "complete")
        # Two representable float32 steps do not qualify as rounding noise.
        self.change_predictions(after[42] / "test_predictions.npz", lambda values: values["minutes"].__setitem__(
            (0, 0), np.nextafter(values["minutes"][0, 0], np.float32(np.inf))))
        with self.assertRaisesRegex(ValueError, "minutes differ"):
            report.shared.paired_game_bootstrap(before, after, repeats=10, allow_duration_rounding=True)
        # Matching durations never permit a changed target or identity.
        original = report.shared.load_predictions(before[42])
        changed = {**original, "points": original["points"].copy()}
        changed["points"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "points differ"):
            report.shared._aligned(original, changed, allow_duration_rounding=True)

    def test_oov_coverage_averages_metrics_over_fitted_seeds(self):
        for seed in (42, 43, 44):
            directory = self.write_run("embeddings", seed)
            path = directory / "metrics.json"
            record = json.loads(path.read_text())
            record["test"]["oov_breakdown"] = dict(
                all_players_seen=dict(examples=4, non_tied_examples=3,
                    outcome_bce=.6 + (seed-43)*.01, non_tie_accuracy=.6 + (seed-43)*.02),
                contains_unseen_player=dict(examples=1, non_tied_examples=1,
                    outcome_bce=.7, non_tie_accuracy=1.))
            path.write_text(json.dumps(record))
        result = report.run(self.root, None, bootstrap_repeats=10)
        rows = result["oov_test_summary"]
        self.assertEqual(rows[0]["examples"], 4)
        self.assertAlmostEqual(rows[0]["outcome_bce_mean"], .6)
        self.assertAlmostEqual(rows[0]["non_tie_accuracy_std"], .02)
        self.assertEqual(rows[1]["fraction"], .2)
        self.assertTrue(rows[1]["too_small_for_comparison"])
        self.assertIn("Unseen-player test coverage", Path(result["results"]).read_text())

    def test_empty_root_fails_before_writing_reports(self):
        with self.assertRaisesRegex(ValueError, "No completed"):
            report.run(self.root, None, bootstrap_repeats=10)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
