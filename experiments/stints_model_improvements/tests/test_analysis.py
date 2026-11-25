"""Numerical and held-out-isolation checks for post-fit player diagnostics."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_model_improvements import analyze


class AnalysisTests(unittest.TestCase):
    def row(self, seed, disabled=False):
        return dict(config=dict(split_policy="chronological", experiment_name="no_identity" if disabled else "low_l2",
            stage="regularization", variant="mlp", seed=seed, identity_disabled=disabled,
            model_config=dict(embedding_l2=0. if disabled else 1e-6)),
            metrics=dict(dev=dict(metrics=dict(outcome_bce=.68 + seed / 1000., non_tie_accuracy=.56))),
            diagnostics=dict(layer="player_embeddings", median_norm=.02 + seed / 1000.,
                initial_median_norm=.08, median_displacement=.07,
                **({} if disabled else dict(original_dev=dict(outcome_bce=.68),
                    masked_dev=dict(metrics=dict(outcome_bce=.69), decision_flip_fraction=.02,
                                    mean_absolute_score_change=.01),
                    shuffled_dev=[dict(metrics=dict(outcome_bce=.70)), dict(metrics=dict(outcome_bce=.72))]))))

    def test_identity_summary_preserves_seed_and_perturbation_meanings(self):
        result = analyze.identity_summary([self.row(1), self.row(2), self.row(3)])
        self.assertAlmostEqual(result["median_norm_mean"], .022)
        self.assertAlmostEqual(result["dev_outcome_bce_mean"], .682)
        self.assertAlmostEqual(result["masked_dev_bce_delta_mean"], .01)
        self.assertAlmostEqual(result["shuffled_dev_bce_delta_mean"], .03)
        self.assertAlmostEqual(result["median_norm_shrinkage_mean"], 1 - .022 / .08)
        disabled = analyze.identity_summary([self.row(1, True), self.row(2, True)])
        self.assertTrue(disabled["identity_disabled"])
        self.assertIsNone(disabled["masked_dev_bce_delta_mean"])
        self.assertIsNone(disabled["shuffled_dev_bce_delta_mean"])

    def test_effects_align_by_player_id_and_zero_seed_spread_is_not_random_evidence(self):
        exposure = {"10": dict(appearances=120, minutes=300.), "2": dict(appearances=10, minutes=40.)}
        coefficients = [(42, {"10": .4, "2": -.2}), (43, {"2": -.2, "10": .4}), (44, {"10": .4, "2": -.2})]
        frame, result = analyze.additive_player_summary(coefficients, exposure, {"10": dict(name="Player Ten")})
        self.assertEqual(frame.player_id.tolist(), ["2", "10"])
        np.testing.assert_allclose(frame.coefficient_mean, [-.2, .4], rtol=1e-14)
        self.assertTrue(result["identical_across_seeds"])
        self.assertEqual(result["maximum_across_seed_coefficient_range"], 0.)
        self.assertEqual(frame.loc[frame.player_id.eq("10"), "player_name"].iloc[0], "Player Ten")
        changed = coefficients[:-1] + [(44, {"10": .5, "2": -.2})]
        _, result = analyze.additive_player_summary(changed, exposure)
        self.assertFalse(result["identical_across_seeds"])
        self.assertAlmostEqual(result["maximum_across_seed_coefficient_range"], .1)

    def test_effects_reject_missing_or_duplicate_identities_and_nonfinite_weights(self):
        exposure = {"1": dict(appearances=1, minutes=1.)}
        for coefficients in ([(42, {"1": .1}), (42, {"1": .1})],
                             [(42, {"2": .1})], [(42, {"1": float("nan")})]):
            with self.subTest(coefficients=coefficients), self.assertRaises(ValueError):
                analyze.additive_player_summary(coefficients, exposure)

    def test_pipeline_uses_dev_diagnostics_and_training_exposure_without_test_prediction_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "prepared"
            source.mkdir()
            player_rows = {f"{side}_player_{slot}_id": [offset + slot, offset + slot]
                          for side, offset in (("home", 0), ("away", 5)) for slot in range(1, 6)}
            pd.DataFrame(dict(duration_seconds=[60., 120.], **player_rows)).to_parquet(
                source / "train_audit.parquet", index=False)
            vocabulary = {str(player): player for player in range(1, 11)}
            analyze._write(root / "matrix.json", dict(seeds=[42, 43, 44], expected_runs=6))
            for experiment, variant in (("low_l2", "mlp"), ("additive", "additive")):
                for seed in (42, 43, 44):
                    directory = root / "chronological" / experiment / f"seed_{seed}"
                    directory.mkdir(parents=True)
                    config = dict(split_policy="chronological", experiment_name=experiment,
                        variant=variant, stage="regularization" if variant == "mlp" else "additive",
                        seed=seed, identity_disabled=False, data_dir=str(source),
                        checkpoint_metric="val_outcome_bce", model_config=dict(embedding_l2=1e-6, additive_l2=1e-4))
                    analyze._write(directory / "config.json", config)
                    analyze._write(directory / "metrics.json", dict(dev=dict(metrics=dict(
                        outcome_bce=.68, non_tie_accuracy=.56)), test={"do_not_use": True}))
                    if variant == "mlp":
                        analyze._write(directory / "embedding_diagnostics.json", self.row(seed)["diagnostics"])
            original_load = np.load
            original_read = pd.read_parquet

            def guarded_load(path, *args, **kwargs):
                self.assertNotIn("test_predictions", str(path))
                return original_load(path, *args, **kwargs)

            def guarded_parquet(path, *args, **kwargs):
                self.assertEqual(Path(path).name, "train_audit.parquet")
                return original_read(path, *args, **kwargs)

            coefficients = {player: int(player) / 100. for player in vocabulary}
            with patch.object(analyze, "_scalar_effects", return_value=(coefficients, vocabulary)), \
                 patch.object(analyze, "_plot", return_value=None), \
                 patch.object(np, "load", side_effect=guarded_load), \
                 patch.object(pd, "read_parquet", side_effect=guarded_parquet):
                result = analyze.run(root, raw_profiles=root / "missing_profiles.parquet", min_appearances=1)
            self.assertEqual(result["run_count"], 6)
            self.assertTrue(Path(result["results"]).is_file())
            summary = analyze._read(result["json"])
            self.assertFalse(summary["test_predictions_read"])
            self.assertEqual(summary["player_rows"], 10)
            markdown = Path(result["results"]).read_text()
            self.assertIn("deterministic control", markdown)
            self.assertIn("not a causal player rating", markdown)
            self.assertIn("Player identity", markdown)

    def test_declared_incomplete_run_matrix_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "chronological/low_l2/seed_42"
            directory.mkdir(parents=True)
            analyze._write(root / "matrix.json", dict(expected_runs=54, seeds=[42, 43, 44]))
            analyze._write(directory / "config.json", dict(split_policy="chronological", experiment_name="low_l2",
                variant="mlp", stage="regularization", seed=42, data_dir=str(root), checkpoint_metric="val_outcome_bce"))
            analyze._write(directory / "metrics.json", dict(dev={"metrics": {}}))
            with self.assertRaisesRegex(ValueError, "every declared fit"):
                analyze.run(root)

    def test_scalar_checkpoint_reader_excludes_oov_and_uses_saved_mapping(self):
        from experiments.stints_model_improvements.model import build_model
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            vocabulary = {"30": 3, "10": 1, "20": 2}
            analyze._write(directory / "vocabulary.json", vocabulary)
            model = build_model(4, "additive")
            model.get_layer("player_effects").set_weights([
                np.array([[999.], [.2], [-.3], [.4]], np.float32)])
            model.save(directory / "best.keras")
            before = (directory / "best.keras").read_bytes()
            actual, restored_vocabulary = analyze._scalar_effects(directory)
            self.assertEqual(restored_vocabulary, vocabulary)
            self.assertEqual(set(actual), {"10", "20", "30"})
            np.testing.assert_allclose([actual[key] for key in ("10", "20", "30")], [.2, -.3, .4])
            self.assertEqual(before, (directory / "best.keras").read_bytes())


if __name__ == "__main__":
    unittest.main()
