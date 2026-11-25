"""Stage selection uses dev only; every fit freezes before final tests."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_model_improvements import run as matrix


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "outputs"
        self.chronological = self.root / "chronological_data"
        self.shuffled = self.root / "shuffled_data"
        self.config = dict(epochs=2, batch_size=2024, threads=1,
                          model_config=dict(feature_count=3))
        self.calls = []
        self.events = []
        self.caches = []
        parents = {name: {"examples": count} for name, count in (("train", 5), ("dev", 2), ("test", 2))}
        for directory, policy, counts in (
            (self.chronological, "chronological", (4, 2, 1)),
            (self.shuffled, "random_stint_once_subset", (4, 1, 2)),
        ):
            directory.mkdir()
            summary = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=60.,
                filter_applies_to=["train", "dev", "test"], source_stints=9,
                retained_stints=7, excluded_stints=2, split_policy=policy, parent_counts=parents,
                counts={name: {"examples": count} for name, count in zip(("train", "dev", "test"), counts)})
            (directory / "summary.json").write_text(json.dumps(summary))
            (directory / "feature_manifest.json").write_text(json.dumps(dict(feature_names=["x0", "x1", "x2"])))

    def fake_cache(self, directory, *, training=True, feature_count=507):
        self.assertEqual(feature_count, 3)
        value = dict(directory=Path(directory).resolve(), training=training)
        self.caches.append(value)
        self.events.append(("cache", training, Path(directory).name))
        return value

    def fake_fit(self, directory, destination, config, *, cache):
        self.assertTrue(cache["training"])
        self.assertEqual(Path(directory).resolve(), cache["directory"])
        destination = Path(destination)
        self.calls.append((Path(directory), destination, config, cache))
        self.events.append(("fit", config["experiment_name"], config["seed"]))
        destination.mkdir(parents=True)
        # no_identity is best overall here, but cannot be chosen as an enabled
        # embedding parent. Test ranks deliberately favor other enabled models.
        dev = {"baseline": .69, "low_l2": .68, "no_l2": .685, "no_identity": .67}.get(
            config["experiment_name"], .675)
        test = {"baseline": .3, "low_l2": .9, "no_l2": .2, "no_identity": .1}.get(
            config["experiment_name"], .4)
        metrics = dict(dev={"metrics": {"outcome_bce": dev + (config["seed"] - 42) * 1e-5}},
                       test={"metrics": {"outcome_bce": test}}, test_evaluated=False)
        (destination / "config.json").write_text(json.dumps(config))
        (destination / "metrics.json").write_text(json.dumps(metrics))
        (destination / "best.keras").write_bytes(b"frozen checkpoint")
        return metrics

    def fake_evaluate(self, destination, *, cache):
        self.assertFalse(cache["training"])
        self.assertEqual(len(self.calls), 54, "All policies and seeds must freeze before final tests")
        for _, run_dir, _, _ in self.calls:
            self.assertTrue((run_dir / "best.keras").is_file())
        destination = Path(destination)
        self.events.append(("test", str(destination.relative_to(self.output))))
        path = destination / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["test_evaluated"] = True
        path.write_text(json.dumps(metrics))
        return metrics["test"]

    def test_specs_isolate_regularization_identity_context_and_additive_inputs(self):
        regularization, context, additive = matrix.experiment_configs("low_l2")
        self.assertEqual([row["experiment_name"] for row in regularization],
                         ["baseline", "low_l2", "no_l2", "no_identity"])
        self.assertEqual([row["embedding_l2"] for row in regularization], [1e-4, 1e-6, 0., 0.])
        self.assertTrue(regularization[-1]["identity_disabled"])
        self.assertTrue(all(row["variant"] == "mlp" for row in regularization))
        self.assertEqual([row["experiment_name"] for row in context],
                         ["context_only", "context_no_identity", "context_embeddings"])
        self.assertTrue(context[1]["identity_disabled"])
        self.assertEqual(context[2]["embedding_l2"], 1e-6)
        self.assertEqual(context[2]["parent_experiment"], "low_l2")
        self.assertEqual([row["variant"] for row in additive], ["additive", "additive_context"])

    def test_embedding_parent_uses_mean_dev_only_and_excludes_identity_disabled(self):
        config = matrix.train.validate_config(self.config)
        for specification in matrix.experiment_configs()[0]:
            for seed in matrix.SEEDS:
                selected = matrix.run_configuration(config, specification, seed)
                self.fake_fit(self.chronological,
                    self.output / "chronological" / selected["experiment_name"] / f"seed_{seed}",
                    selected, cache=dict(directory=self.chronological, training=True))
        selected, means = matrix.choose_embedding_parent(self.output, "chronological")
        self.assertEqual(selected, "low_l2")
        self.assertEqual(set(means), {"baseline", "low_l2", "no_l2"})
        self.assertAlmostEqual(means["low_l2"], .68001)

    def test_policy_fits_27_runs_in_stage_order_with_one_shared_cache(self):
        with patch.object(matrix.train, "load_cache", side_effect=self.fake_cache) as load, \
             patch.object(matrix.train, "run", side_effect=self.fake_fit) as fit, \
             patch.object(matrix.train, "evaluate", side_effect=AssertionError("Policy fit must not read test")):
            matrix.fit_policy(self.output, "chronological", self.chronological, self.config)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(fit.call_count, 27)
        expected = [(name, seed) for name in (
            "baseline", "low_l2", "no_l2", "no_identity", "context_only", "context_no_identity",
            "context_embeddings", "additive", "additive_context") for seed in (42, 43, 44)]
        self.assertEqual([(config["experiment_name"], config["seed"]) for _, _, config, _ in self.calls], expected)
        self.assertEqual(len({id(cache) for _, _, _, cache in self.calls}), 1)
        for _, _, config, _ in self.calls:
            self.assertEqual(config["batch_size"], 2024)
            self.assertEqual(config["label_kind"], "outcome")
        parent = json.loads((self.output / "chronological/context_parent.json").read_text())
        self.assertEqual(parent["selected_parent"], "low_l2")
        self.assertFalse(parent["test_used"])
        context_configs = [config for _, _, config, _ in self.calls
                           if config["experiment_name"] == "context_embeddings"]
        self.assertTrue(all(config["model_config"]["embedding_l2"] == 1e-6 for config in context_configs))

    def test_identical_policy_resumes_without_fitting_and_rejects_changed_configuration(self):
        with patch.object(matrix.train, "load_cache", side_effect=self.fake_cache), \
             patch.object(matrix.train, "run", side_effect=self.fake_fit):
            matrix.fit_policy(self.output, "chronological", self.chronological, self.config)
        paths = list((self.output / "chronological").rglob("config.json"))
        before = {path: path.read_bytes() for path in paths}
        with patch.object(matrix.train, "load_cache", side_effect=self.fake_cache), \
             patch.object(matrix.train, "run", side_effect=AssertionError("Refitting completed policy")):
            matrix.fit_policy(self.output, "chronological", self.chronological, self.config)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                matrix.fit_policy(self.output, "chronological", self.chronological,
                                  self.config | dict(epochs=3))
        self.assertEqual(before, {path: path.read_bytes() for path in paths})

    def test_global_matrix_freezes_all_54_before_test_and_reuses_one_test_cache_per_policy(self):
        report = SimpleNamespace(run=lambda root: dict(run_count=54, root=str(root)))
        with patch.object(matrix.train, "load_cache", side_effect=self.fake_cache), \
             patch.object(matrix.train, "run", side_effect=self.fake_fit), \
             patch.object(matrix.train, "evaluate", side_effect=self.fake_evaluate) as evaluate, \
             patch.dict(sys.modules, {"experiments.stints_model_improvements.report": report}):
            result = matrix.run(self.output, self.chronological, self.shuffled,
                                self.config, parallel=False)
        self.assertEqual(result["run_count"], 54)
        self.assertEqual(evaluate.call_count, 54)
        self.assertEqual([cache["training"] for cache in self.caches], [True, True, False, False])
        first_test = next(index for index, event in enumerate(self.events) if event[0] == "test")
        self.assertEqual(sum(event[0] == "fit" for event in self.events[:first_test]), 54)
        for policy in ("chronological", "shuffled"):
            self.assertEqual(json.loads((self.output / policy / "context_parent.json").read_text())["selected_parent"], "low_l2")


if __name__ == "__main__":
    unittest.main()
