"""The new split comparison must freeze every model before any test call."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.stints_game_split_vq32 import run


class GlobalTestBarrierTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = (Path(self.temporary.name)/"outputs").resolve()
        self.data = (Path(self.temporary.name)/"data").resolve()
        self.root.mkdir()
        self.config = run.configuration(dict(epochs=1))
        self.seeds = (42,)
        self.vocabulary = {"123": 1}
        self.cache = dict(team_identity_sha256="identities", team_vocabulary=self.vocabulary)
        self.cache_patch = patch.object(run.team_data, "load_cache", return_value=self.cache)
        self.cache_patch.start()
        self.code_patch = patch.object(run, "code_hashes", return_value={"source.py": "code"})
        self.code_patch.start()
        run.base.write_json(self.root/"matrix.json", dict(config=self.config, data_dir=str(self.data),
            seeds=list(self.seeds), policies=list(run.POLICIES), data_sha256={}, code_sha256=run.code_hashes()))
        for policy in run.POLICIES:
            policy_dir = self.data/policy
            directory = policy_dir/"seed_42"
            directory.mkdir(parents=True)
            (policy_dir/"stints_audit.parquet").write_bytes(b"identity-only audit")
            for name in ("profiles.npy", "feature_manifest.json", "preprocessing.json", "train.npz", "dev.npz", "test.npz",
                         "split_assignments.parquet", "summary.json"):
                (directory/name).write_bytes(name.encode())
            configs = run.training_configs(self.config, 42)
            for stage in run.STAGES:
                output = self.root/policy/"seed_42"/stage
                output.mkdir(parents=True)
                (output/"best.pt").write_bytes(f"{policy}-{stage}".encode())
                record = dict(training=configs[stage], input_sha256=run.base.provenance(directory),
                    game_split_experiment=run._context(policy, 42), checkpoint_metric="dev_bce",
                    test_used_during_training=False)
                if stage != "continuous":
                    parent = output.parent/("continuous" if stage == "vq32" else "vq32")
                    record["parent_checkpoint_sha256"] = run.base.digest(parent/"best.pt")
                if stage in run.team.MODES:
                    record["team_identity_sha256"] = "identities"
                    run.base.write_json(output/"team_vocabulary.json", self.vocabulary)
                run.base.write_json(output/"config.json", record)
                score = .68 + .001*run.STAGES.index(stage)
                run.base.write_json(output/"metrics.json", dict(best_epoch=0, test_evaluated=False,
                    dev=dict(model=dict(bce=score)), test=dict(model=dict(bce=1-score))))
        run.dev_selection(self.root, self.seeds)

    def tearDown(self):
        self.code_patch.stop()
        self.cache_patch.stop()
        self.temporary.cleanup()

    def test_incomplete_other_policy_blocks_all_test_inference(self):
        missing = self.root/"chronological_game/seed_42/team_composition/metrics.json"
        missing.unlink()
        with patch.object(run.base, "evaluate_test") as continuous, \
             patch.object(run.vq, "evaluate_test") as quantized, \
             patch.object(run.team, "evaluate_test") as pooling:
            with self.assertRaisesRegex(ValueError, "Complete all 10 fits"):
                run.evaluate_all(self.root, self.data, self.config, self.seeds)
            for evaluator in (continuous, quantized, pooling):
                evaluator.assert_not_called()

    def test_lock_catches_checkpoint_tampering_before_any_test_call(self):
        lock = run.freeze(self.root, self.data, self.config, self.seeds)
        self.assertEqual(lock["runs"], 10)
        self.assertTrue(lock["all_models_frozen_before_test"])
        (self.root/"chronological_game/seed_42/team_composition/best.pt").write_bytes(b"changed")
        with patch.object(run.base, "evaluate_test") as evaluator:
            with self.assertRaisesRegex(ValueError, "Frozen whole-game comparison changed"):
                run.evaluate_all(self.root, self.data, self.config, self.seeds)
            evaluator.assert_not_called()

    def test_dev_selection_ignores_better_test_scores(self):
        selection = run.dev_selection(self.root, self.seeds)
        for policy in run.POLICIES:
            self.assertEqual(selection["policies"][policy]["selected_stage"], "mean")
        self.assertFalse(selection["test_used_for_selection"])

    def test_preexisting_test_results_cannot_be_retroactively_frozen(self):
        output = self.root/"random_game/seed_42/mean/metrics.json"
        run.base.write_json(output, run.base.read_json(output) | dict(test_evaluated=True))
        with self.assertRaisesRegex(ValueError, "before the global freeze"):
            run.freeze(self.root, self.data, self.config, self.seeds)

    def test_source_changes_before_freeze_are_rejected(self):
        with patch.object(run, "code_hashes", return_value={"source.py": "changed"}):
            with self.assertRaisesRegex(ValueError, "source code changed"):
                run.freeze(self.root, self.data, self.config, self.seeds)


if __name__ == "__main__":
    unittest.main()
