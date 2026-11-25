"""Exercise matrix orchestration with frozen dummy fits, without training."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.stints_embedding_only import run as matrix


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "outputs"
        self.chronological = self.root / "chronological_data"
        self.shuffled = self.root / "shuffled_data"
        self.config = dict(epochs=2, batch_size=2024, threads=1,
                           model_config=dict(player_embedding_dim=2, encoder_hidden_dim=4,
                                             pooled_dim=3, scorer_hidden_dim=4))
        self.calls, self.events, self.caches = [], [], []
        self.vocabulary = {"1": 1}
        self.hashes = {"summary.json": "unchanged-input-fingerprint"}
        parent = {name: {"examples": count} for name, count in (("train", 5), ("dev", 2), ("test", 2))}
        for directory, policy, counts in (
            (self.chronological, "chronological", (4, 2, 1)),
            (self.shuffled, "random_stint_once_subset", (4, 1, 2)),
        ):
            directory.mkdir()
            summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
                filter_applies_to=["train", "dev", "test"], source_stints=9,
                retained_stints=7, excluded_stints=2, split_policy=policy, parent_counts=parent,
                counts={name: {"examples": count} for name, count in zip(("train", "dev", "test"), counts)})
            (directory / "summary.json").write_text(json.dumps(summary))
        # No fixed-statistics manifest or NPZ archives are necessary to plan
        # this matrix; loaders and actual network fitting are mocked below.

    def fake_cache(self, directory, *, training=True):
        cache = dict(directory=Path(directory).resolve(), training=training,
                     vocabulary=self.vocabulary, hashes=self.hashes)
        self.caches.append(cache)
        self.events.append(("cache", training, cache["directory"].name))
        return cache

    def fake_fit(self, directory, destination, config, *, cache):
        self.assertTrue(cache["training"])
        self.assertEqual(Path(directory).resolve(), cache["directory"])
        self.assertEqual(config["batch_size"], 2024)
        self.assertEqual(config["label_kind"], "outcome")
        self.assertIs(config["identity_disabled"], False)
        self.assertNotIn("feature_count", config["model_config"])
        destination = Path(destination)
        self.calls.append((Path(directory), destination, config, cache))
        self.events.append(("fit", config["experiment_name"], config["seed"]))
        destination.mkdir(parents=True)
        # Real config records carry extra provenance fields. Resume compares
        # the requested configuration, while permitting those saved fields.
        expected_inputs = {"home_ids", "away_ids", "minutes"}
        if config["variant"] == "embedding_context":
            expected_inputs.add("context")
        saved = config | dict(data_dir=str(directory), uses_fixed_player_statistics=False,
            model_input_names=sorted(expected_inputs), test_used_during_training=False,
            checkpoint_metric="val_outcome_bce", input_sha256=cache["hashes"])
        (destination / "config.json").write_text(json.dumps(saved))
        metrics = {key: config[key] for key in ("experiment_name", "stage", "variant")}
        metrics.update(test_evaluated=False, best_epoch=1, epochs_completed=2,
            train={"metrics": {"examples": 4, "outcome_bce": .68}},
            dev={"metrics": {"examples": 2, "outcome_bce": .69}})
        (destination / "metrics.json").write_text(json.dumps(metrics))
        (destination / "vocabulary.json").write_text(json.dumps(cache["vocabulary"]))
        (destination / "best.keras").write_bytes(b"frozen dummy checkpoint")
        return metrics

    def fake_evaluate(self, destination, *, cache):
        self.assertFalse(cache["training"])
        self.assertEqual(len(self.calls), 24, "Every policy/variant/seed must fit before any final test")
        for _, run_directory, _, _ in self.calls:
            self.assertTrue((run_directory / "best.keras").is_file())
        destination = Path(destination)
        self.assertEqual(destination.relative_to(self.output).parts[0],
                         "chronological" if cache["directory"] == self.chronological else "shuffled")
        self.events.append(("test", str(destination.relative_to(self.output))))
        path = destination / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics.update(test_evaluated=True, test={"metrics": {"examples": 2, "outcome_bce": .70}})
        path.write_text(json.dumps(metrics))
        return metrics["test"]

    def mocked_matrix(self):
        stack = ExitStack()
        stack.enter_context(patch.object(matrix.train, "load_cache", side_effect=self.fake_cache))
        self.fit = stack.enter_context(patch.object(matrix.train, "run", side_effect=self.fake_fit))
        self.evaluate = stack.enter_context(patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate))
        stack.enter_context(patch("builtins.print"))
        report = SimpleNamespace(run=lambda root: dict(run_count=24, root=str(root)))
        stack.enter_context(patch.dict(sys.modules, {"experiments.stints_embedding_only.report": report}))
        return stack

    def test_specs_pair_regularization_and_context_with_the_same_seeds(self):
        specifications = matrix.specifications()
        self.assertEqual([row["experiment_name"] for row in specifications],
                         ["embeddings", "embeddings_no_l2", "embeddings_context", "embeddings_context_no_l2"])
        self.assertEqual([row["embedding_l2"] for row in specifications], [1e-6, 0., 1e-6, 0.])
        self.assertEqual([row["variant"] for row in specifications],
                         ["embedding_only", "embedding_only", "embedding_context", "embedding_context"])
        self.assertEqual([row["parent_experiment"] for row in specifications[2:]],
                         ["embeddings", "embeddings_no_l2"])
        self.assertEqual(tuple(matrix.SEEDS), (42, 43, 44))

    def test_policy_reuses_one_training_cache_for_twelve_fits_and_never_evaluates_test(self):
        config = matrix.train.validate_config(self.config)
        with self.mocked_matrix():
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.evaluate.assert_not_called()
        self.assertEqual(len(self.caches), 1)
        self.assertEqual(len(self.calls), 12)
        self.assertEqual(len({id(cache) for _, _, _, cache in self.calls}), 1)
        expected = [(row["experiment_name"], seed) for row in matrix.specifications() for seed in matrix.SEEDS]
        self.assertEqual([(config["experiment_name"], config["seed"]) for _, _, config, _ in self.calls], expected)

    def test_identical_policy_resumes_and_changed_hyperparameters_are_rejected(self):
        config = matrix.train.validate_config(self.config)
        with self.mocked_matrix():
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.reset_mock()
            paths = list(self.output.rglob("config.json"))
            before = {path: path.read_bytes() for path in paths}
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.assert_not_called()
            for changed in (config | dict(epochs=3),
                            config | dict(model_config=config["model_config"] | dict(player_embedding_dim=3))):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "config differs"):
                    matrix.fit_policy(self.output, "chronological", self.chronological, changed)
            self.fit.assert_not_called()
        self.assertEqual(before, {path: path.read_bytes() for path in paths})

    def test_all_twenty_four_fits_freeze_before_test_with_one_test_cache_per_policy(self):
        with self.mocked_matrix():
            result = matrix.run(self.output, self.chronological, self.shuffled, self.config, parallel=False)
            self.assertEqual(self.fit.call_count, 24)
            self.assertEqual(self.evaluate.call_count, 24)
        self.assertEqual(result["run_count"], 24)
        self.assertEqual([cache["training"] for cache in self.caches], [True, True, False, False])
        for directory in (self.chronological, self.shuffled):
            fits = [call for call in self.calls if call[0] == directory]
            self.assertEqual(len(fits), 12)
            self.assertEqual(len({id(call[3]) for call in fits}), 1)
        first_test = next(index for index, event in enumerate(self.events) if event[0] == "test")
        self.assertEqual(sum(event[0] == "fit" for event in self.events[:first_test]), 24)
        record = json.loads((self.output / "matrix.json").read_text())
        self.assertFalse(record["uses_fixed_player_statistics"])
        self.assertTrue(record["test_after_all_checkpoints_frozen"])
        self.assertEqual(record["expected_runs"], 24)

    def test_incomplete_matrix_cannot_open_test_cache_or_evaluate(self):
        def incomplete_fit(directory, destination, config, *, cache):
            if Path(destination).relative_to(self.output).parts == (
                    "shuffled", "embeddings_context_no_l2", "seed_44"):
                return None
            return self.fake_fit(directory, destination, config, cache=cache)

        with self.mocked_matrix(), patch.object(matrix.train, "run", side_effect=incomplete_fit):
            with self.assertRaisesRegex(ValueError, "24 checkpoints"):
                matrix.run(self.output, self.chronological, self.shuffled, self.config, parallel=False)
            self.evaluate.assert_not_called()
        self.assertEqual(len(self.calls), 23)
        self.assertTrue(all(cache["training"] for cache in self.caches))

    def test_no_test_mode_fits_matrix_without_test_cache_and_resume_preserves_records(self):
        with self.mocked_matrix():
            matrix.run(self.output, self.chronological, self.shuffled, self.config,
                       parallel=False, evaluate_test=False)
            self.assertEqual(self.fit.call_count, 24)
            self.evaluate.assert_not_called()
            self.assertTrue(all(cache["training"] for cache in self.caches))
            before = {path: path.read_bytes() for path in self.output.rglob("*.json")}
            self.fit.reset_mock()
            matrix.run(self.output, self.chronological, self.shuffled, self.config,
                       parallel=False, evaluate_test=False)
            self.fit.assert_not_called()
            self.evaluate.assert_not_called()
        self.assertEqual(before, {path: path.read_bytes() for path in self.output.rglob("*.json")})

    def test_matrix_resume_rejects_configuration_and_dataset_path_drift_before_loading_data(self):
        with self.mocked_matrix():
            matrix.run(self.output, self.chronological, self.shuffled, self.config, parallel=False)
            cached = len(self.caches)
            self.fit.reset_mock()
            self.evaluate.reset_mock()
            with self.assertRaisesRegex(ValueError, "Matrix configuration differs"):
                matrix.run(self.output, self.chronological, self.shuffled,
                           self.config | dict(epochs=3), parallel=False)
            # Swapping between distinct, equally declared cohort locations is
            # still a matrix change and cannot silently reuse fitted outputs.
            replacement = self.root / "another_chronological_data"
            replacement.mkdir()
            (replacement / "summary.json").write_bytes((self.chronological / "summary.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "Matrix configuration differs"):
                matrix.run(self.output, replacement, self.shuffled, self.config, parallel=False)
            self.assertEqual(len(self.caches), cached)
            self.fit.assert_not_called()
            self.evaluate.assert_not_called()

    def test_training_only_matrix_can_resume_into_final_tests_without_refitting_or_downgrading(self):
        with self.mocked_matrix():
            matrix.run(self.output, self.chronological, self.shuffled, self.config,
                       parallel=False, evaluate_test=False)
            path = self.output / "matrix.json"
            self.assertFalse(json.loads(path.read_text())["evaluate_test"])
            self.fit.reset_mock()
            self.evaluate.assert_not_called()
            matrix.run(self.output, self.chronological, self.shuffled, self.config,
                       parallel=False, evaluate_test=True)
            self.fit.assert_not_called()
            self.assertEqual(self.evaluate.call_count, 24)
            self.assertTrue(json.loads(path.read_text())["evaluate_test"])
            evaluated_record = path.read_bytes()
            self.evaluate.reset_mock()
            matrix.run(self.output, self.chronological, self.shuffled, self.config,
                       parallel=False, evaluate_test=False)
            self.fit.assert_not_called()
            self.evaluate.assert_not_called()
            self.assertEqual(path.read_bytes(), evaluated_record)

    def test_policy_resume_rejects_missing_checkpoint_vocabulary_or_config(self):
        config = matrix.train.validate_config(self.config)
        with self.mocked_matrix():
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.reset_mock()
            output = self.output / "chronological/embeddings/seed_42"
            for filename in ("best.keras", "vocabulary.json", "config.json"):
                path = output / filename
                original = path.read_bytes()
                path.unlink()
                with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, f"missing {filename}"):
                    matrix.fit_policy(self.output, "chronological", self.chronological, config)
                path.write_bytes(original)
            self.fit.assert_not_called()

    def test_policy_resume_rejects_input_content_vocabulary_and_saved_dataset_drift(self):
        config = matrix.train.validate_config(self.config)
        with self.mocked_matrix():
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.reset_mock()
            self.hashes = {"summary.json": "changed-input-fingerprint"}
            with self.assertRaisesRegex(ValueError, "training inputs differ"):
                matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.hashes = {"summary.json": "unchanged-input-fingerprint"}
            self.vocabulary = {"2": 1}
            with self.assertRaisesRegex(ValueError, "vocabulary differs"):
                matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.vocabulary = {"1": 1}
            path = self.output / "chronological/embeddings/seed_42/config.json"
            saved = json.loads(path.read_text())
            saved["data_dir"] = str(self.shuffled)
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "dataset path differs"):
                matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.assert_not_called()

    def test_barrier_requires_expected_paths_even_if_stray_metrics_make_the_count_twenty_four(self):
        def wrong_path_fit(directory, destination, config, *, cache):
            result = self.fake_fit(directory, destination, config, cache=cache)
            if Path(destination).relative_to(self.output).parts == (
                    "shuffled", "embeddings_context_no_l2", "seed_44"):
                Path(destination).rename(Path(destination).with_name("seed_99"))
            return result

        with self.mocked_matrix(), patch.object(matrix.train, "run", side_effect=wrong_path_fit):
            with self.assertRaisesRegex(ValueError, "expected run paths.*seed_44.*seed_99"):
                matrix.run(self.output, self.chronological, self.shuffled, self.config, parallel=False)
            self.evaluate.assert_not_called()
        self.assertEqual(len(list(self.output.glob("*/*/seed_*/metrics.json"))), 24)
        self.assertTrue(all(cache["training"] for cache in self.caches))

    def test_barrier_checks_all_checkpoint_files_before_any_test_cache(self):
        def missing_checkpoint_fit(directory, destination, config, *, cache):
            result = self.fake_fit(directory, destination, config, cache=cache)
            if Path(destination).relative_to(self.output).parts == (
                    "shuffled", "embeddings_context_no_l2", "seed_44"):
                (Path(destination) / "best.keras").unlink()
            return result

        with self.mocked_matrix(), patch.object(matrix.train, "run", side_effect=missing_checkpoint_fit):
            with self.assertRaisesRegex(ValueError, "missing best.keras"):
                matrix.run(self.output, self.chronological, self.shuffled, self.config, parallel=False)
            self.evaluate.assert_not_called()
        self.assertEqual(len(self.calls), 24)
        self.assertTrue(all(cache["training"] for cache in self.caches))

    def test_completion_metadata_must_have_finite_dev_metrics_and_valid_epochs(self):
        config = matrix.train.validate_config(self.config)
        with self.mocked_matrix():
            matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.reset_mock()
            path = self.output / "chronological/embeddings/seed_42/metrics.json"
            original = json.loads(path.read_text())
            for update in (dict(best_epoch=0), dict(epochs_completed=3),
                           dict(dev={"metrics": {"examples": 2, "outcome_bce": float("nan")}}),
                           dict(test_evaluated="false")):
                path.write_text(json.dumps(original | update))
                with self.subTest(update=update), self.assertRaises(ValueError):
                    matrix.fit_policy(self.output, "chronological", self.chronological, config)
            self.fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
