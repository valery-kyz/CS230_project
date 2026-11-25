"""Paired attention runs, capacity gating, and checkpoint freeze discipline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_unfiltered_bce import attention


def score(bce=.69, accuracy=.55):
    return dict(bce=bce, decisive_accuracy=accuracy)


class AttentionRunTests(unittest.TestCase):
    def setUp(self):
        self.settings = attention.read_json(attention.ROOT / "attention_config.json")

    def records(self):
        return [dict(variant=variant, seed=seed, dev={"model": score()})
                for variant in self.settings["variants"] for seed in self.settings["seeds"]]

    def write_checkpoints(self, output):
        for row in self.records():
            directory = output / row["variant"] / f"seed_{row['seed']}"
            directory.mkdir(parents=True)
            (directory / "best.pt").write_bytes(f"{row['variant']}-{row['seed']}".encode())

    def test_fixed_variants_share_training_controls_and_reject_wrong_architecture(self):
        attention.validate_settings(self.settings)
        mean = attention.training_config(self.settings, "mean", 42)
        pma = attention.training_config(self.settings, "pma", 42)
        self.assertEqual({k: v for k, v in mean.items() if k != "model_config"},
                         {k: v for k, v in pma.items() if k != "model_config"})
        self.assertEqual(mean["model_config"]["pooling"], "mean")
        self.assertEqual(pma["model_config"]["pooling"], "pma")
        self.assertEqual((mean["dropout"], mean["l2"], mean["learning_rate"]), (0., .001, .001))
        changed = copy.deepcopy(self.settings)
        changed["model_config"]["query_count"] = 2
        with self.assertRaisesRegex(ValueError, "agreed widths/query count"):
            attention.validate_settings(changed)

    def test_freeze_requires_every_pair_and_detects_checkpoint_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            self.write_checkpoints(output)
            rows = self.records()
            for incomplete in (rows[:-1], [*rows[:-1], rows[0]]):
                with self.assertRaisesRegex(ValueError, "Every variant/seed"):
                    attention.freeze_models(output, self.settings, incomplete)
            frozen = attention.freeze_models(output, self.settings, rows)
            self.assertEqual(len(frozen["checkpoint_sha256"]), 6)
            self.assertFalse(frozen["test_evaluated_at_freeze"])
            self.assertEqual(attention.freeze_models(output, self.settings, rows), frozen)
            (output / "pma/seed_44/best.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen attention"):
                attention.freeze_models(output, self.settings, rows)
            with patch.object(attention, "evaluate_test") as evaluate:
                with self.assertRaisesRegex(ValueError, "changed after freezing"):
                    attention.evaluate_all(output / "data", output, self.settings)
                # Earlier intact checkpoints may be evaluated; the altered one never is.
                self.assertNotIn(output / "pma/seed_44", [call.args[1] for call in evaluate.call_args_list])

    @staticmethod
    def partition(split):
        return dict(home_indices=np.zeros((3, 5), dtype=np.int64),
                    away_indices=np.ones((3, 5), dtype=np.int64),
                    target=np.array([0., .5, 1.], np.float32),
                    row_indices=np.arange(3, dtype=np.int64) + (0 if split == "train" else 3))

    def execute_mocked(self, root, *, capacity_failure=False):
        output = root / "outputs"
        events, fitted, evaluated = [], [], []

        def capacity(*args, **kwargs):
            events.append("capacity")
            if capacity_failure:
                raise RuntimeError("capacity failure")
            return []

        def fit(data, destination, config, **kwargs):
            self.assertEqual(events[0], "capacity")
            self.assertIs(kwargs["model_class"], attention.StintAttention)
            destination.mkdir(parents=True)
            (destination / "best.pt").write_bytes(f"{destination.parent.name}-{config['seed']}".encode())
            variant = config["model_config"]["pooling"]
            fitted.append((variant, config["seed"]))
            events.append("fit")
            bce = .688 + (.0002 if variant == "mean" else 0.)
            return dict(best_epoch=2, last_epoch=14,
                        train={"model": score(.687), "constant_baseline": score(.693, .5)},
                        dev={"model": score(bce), "constant_baseline": score(.693, .5)})

        def evaluate(data, destination, **kwargs):
            self.assertEqual(len(fitted), 6)
            frozen = attention.read_json(output / "frozen_models.json")
            self.assertEqual(len(frozen["checkpoint_sha256"]), 6)
            self.assertFalse(frozen["test_evaluated_at_freeze"])
            self.assertIs(kwargs["model_class"], attention.StintAttention)
            variant, seed = destination.parent.name, int(destination.name.removeprefix("seed_"))
            evaluated.append((variant, seed))
            events.append("test")
            return dict(model=score(.689 if variant == "mean" else .6889),
                        constant_baseline=score(.693, .5), input_sha256={"train.npz": str(seed)})

        def partition(data, name, count):
            self.assertIn(name, ("train", "dev"), "search must not load test partitions")
            return self.partition(name)

        with patch.object(attention, "run_capacity_checks", side_effect=capacity), \
             patch.object(attention, "load_profiles", return_value=(np.zeros((10, 507), np.float32), {}, {})), \
             patch.object(attention, "load_partition", side_effect=partition), \
             patch.object(attention, "run", side_effect=fit), \
             patch.object(attention, "evaluate_test", side_effect=evaluate):
            result = attention.run_experiment(root / "data", output, self.settings,
                                              reference_dir=root / "no_references")
        return result, fitted, evaluated, events, output

    def test_all_six_models_are_frozen_before_both_predefined_test_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, fitted, evaluated, events, output = self.execute_mocked(Path(temporary))
            pairs = {(variant, seed) for variant in ("mean", "pma") for seed in (42, 43, 44)}
            self.assertEqual(set(fitted), pairs)
            self.assertEqual(set(evaluated), pairs)
            self.assertEqual(events, ["capacity", *(["fit"]*6), *(["test"]*6)])
            self.assertEqual(len(result["runs"]), 6)
            for pair in result["paired_pma_minus_mean"]:
                self.assertAlmostEqual(pair["dev_bce_difference"], -.0002)
                self.assertAlmostEqual(pair["test_bce_difference"], -.0001)
            self.assertTrue(attention.read_json(output / "progress.json")["test_evaluated"])
            self.assertTrue((output / "RESULTS.md").is_file())

    def test_failed_capacity_check_prevents_any_full_fit_or_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(attention, "run") as fit, patch.object(attention, "evaluate_test") as evaluate, \
                 patch.object(attention, "run_capacity_checks", side_effect=RuntimeError("capacity failure")):
                with self.assertRaisesRegex(RuntimeError, "capacity failure"):
                    attention.run_experiment(root / "data", root / "output", self.settings)
                fit.assert_not_called()
                evaluate.assert_not_called()
            self.assertFalse((root / "output/frozen_models.json").exists())

    def test_resume_rejects_changed_settings_before_capacity_or_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, _, output = self.execute_mocked(root)
            settings = copy.deepcopy(self.settings)
            settings["learning_rate"] = .002
            with patch.object(attention, "run_capacity_checks") as capacity:
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    attention.run_experiment(root / "data", output, settings, resume=True)
                capacity.assert_not_called()

    def test_reference_comparison_rejects_mismatched_saved_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            previous = dict(configuration="config_02", results=[dict(seed=seed,
                metrics=dict(input_sha256={"train.npz": "different"})) for seed in (42, 43, 44)])
            (root / "test_summary.json").write_text(json.dumps(previous))
            tests = [dict(variant="mean", seed=seed, metrics=dict(input_sha256={"train.npz": str(seed)}))
                     for seed in (42, 43, 44)]
            with self.assertRaisesRegex(ValueError, "data/splits differ"):
                attention.reference_rows(root, self.settings, tests)


if __name__ == "__main__":
    unittest.main()
