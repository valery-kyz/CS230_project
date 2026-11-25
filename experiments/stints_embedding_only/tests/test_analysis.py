"""Identity alignment, rotation invariance, and DEV-only analysis checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.stints_embedding_only import analyze


class AnalysisTests(unittest.TestCase):
    def row(self, seed, experiment="embeddings", bce=.68):
        return dict(config=dict(split_policy="chronological", experiment_name=experiment,
            seed=seed, model_config=dict(embedding_l2=1e-6)), dev=dict(metrics=dict(
                outcome_bce=bce, non_tie_accuracy=.56)), diagnostics=dict(identity_path=True,
            median_norm=.1 + (seed - 42) * .01, initial_median_norm=.08, median_displacement=.07,
            original_dev=dict(outcome_bce=bce), masked_dev=dict(metrics=dict(outcome_bce=bce + .02),
                decision_flip_fraction=.03, mean_absolute_score_change=.04),
            shuffled_dev=[dict(metrics=dict(outcome_bce=bce + .01), decision_flip_fraction=.01),
                          dict(metrics=dict(outcome_bce=bce + .03), decision_flip_fraction=.03)]))

    def test_seed_summary_keeps_mask_and_shuffle_meanings(self):
        result = analyze.identity_summary([self.row(seed) for seed in (42, 43, 44)])
        self.assertAlmostEqual(result["median_norm_mean"], .11)
        self.assertAlmostEqual(result["median_norm_std"], .01)
        self.assertAlmostEqual(result["dev_outcome_bce_mean"], .68)
        self.assertAlmostEqual(result["masked_dev_bce_delta_mean"], .02)
        self.assertAlmostEqual(result["shuffled_dev_bce_delta_mean"], .02)
        self.assertAlmostEqual(result["masked_dev_decision_flips_mean"], .03)
        self.assertEqual(result["seeds"], [42, 43, 44])
        with self.assertRaisesRegex(ValueError, "Duplicate seeds"):
            analyze.identity_summary([self.row(42), self.row(42)])

    def test_cross_seed_neighbors_align_ids_and_are_orthogonal_rotation_invariant(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(20, 8))
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        permutation = rng.permutation(20)
        ids = np.asarray([str(index + 10) for index in range(20)])
        rows = [dict(seed=42, player_ids=ids, vectors=vectors, reliable=np.ones(20, bool)),
                dict(seed=43, player_ids=ids[permutation], vectors=(vectors @ rotation)[permutation],
                     reliable=np.ones(20, bool))]
        summary = analyze.cross_seed_neighbors(rows)
        self.assertEqual(summary["common_reliable_players"], 20)
        self.assertEqual(summary["mean_neighbor_overlap"], 1.)
        self.assertAlmostEqual(summary["random_expected_overlap"], 5 / 19)
        rows[1]["reliable"][np.where(ids[permutation] == "10")[0][0]] = False
        self.assertEqual(analyze.cross_seed_neighbors(rows)["common_reliable_players"], 19)
        self.assertEqual(analyze.cross_seed_neighbors(rows)["mean_neighbor_overlap"], 1.)

    def test_cross_seed_neighbors_reject_bad_alignment_and_exclude_zero_rows(self):
        row = dict(seed=42, player_ids=["1", "2", "3"],
                   vectors=np.array([[0., 0.], [1., 0.], [0., 1.]]), reliable=[True] * 3)
        other = dict(row, seed=43)
        self.assertEqual(analyze.cross_seed_neighbors([row, other])["common_reliable_players"], 2)
        with self.assertRaisesRegex(ValueError, "align"):
            analyze.cross_seed_neighbors([row, dict(other, player_ids=["1", "1", "3"])])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            analyze.cross_seed_neighbors([row, dict(other, vectors=np.full((3, 2), np.nan))])

    def test_checkpoint_reader_uses_saved_mapping_excludes_oov_and_rejects_stats(self):
        import keras
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            vocabulary = {"30": 3, "10": 1, "20": 2}
            analyze._write(directory / "vocabulary.json", vocabulary)
            for statistics in (False, True):
                home = keras.Input((5,), dtype="int32", name="home_ids")
                away = keras.Input((5,), dtype="int32", name="away_ids")
                minutes = keras.Input((1,), name="minutes")
                embedding = keras.layers.Embedding(4, 8, name="player_embeddings")
                features = [keras.layers.Flatten()(embedding(home)),
                            keras.layers.Flatten()(embedding(away)), minutes]
                inputs = [home, away, minutes]
                if statistics:
                    stats = keras.Input((5, 507), name="home_stats")
                    inputs.append(stats)
                    features.append(keras.layers.Flatten()(stats))
                network = keras.Model(inputs, keras.layers.Dense(1)(keras.layers.Concatenate()(features)))
                table = np.arange(32, dtype=np.float32).reshape(4, 8)
                embedding.set_weights([table])
                np.save(directory / "initial_identity.npy", np.zeros((4, 8), np.float32))
                network.save(directory / "best.keras")
                checkpoint_before = (directory / "best.keras").read_bytes()
                if statistics:
                    with self.assertRaisesRegex(ValueError, "statistics"):
                        analyze._embedding_table(directory)
                else:
                    ids, actual, initial, restored_vocabulary = analyze._embedding_table(directory)
                    self.assertEqual(ids, ["10", "20", "30"])
                    np.testing.assert_array_equal(actual, table[1:])
                    np.testing.assert_array_equal(initial, np.zeros((3, 8)))
                    self.assertEqual(restored_vocabulary, vocabulary)
                self.assertEqual(checkpoint_before, (directory / "best.keras").read_bytes())

    def test_pipeline_uses_training_metadata_and_dev_selection_without_test_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "prepared"
            source.mkdir()
            columns = {f"{side}_player_{slot}_id": [offset + slot, offset + slot]
                       for side, offset in (("home", 0), ("away", 5)) for slot in range(1, 6)}
            pd.DataFrame(dict(duration_seconds=[60., 120.], **columns)).to_parquet(
                source / "train_audit.parquet", index=False)
            analyze._write(root / "matrix.json", dict(seeds=[42, 43, 44], expected_runs=6))
            vocabulary = {str(player): player for player in range(1, 11)}
            for experiment, dev_bce, test_bce in (("embeddings", .67, .99), ("embeddings_no_l2", .69, .01)):
                for seed in (42, 43, 44):
                    directory = root / "chronological" / experiment / f"seed_{seed}"
                    directory.mkdir(parents=True)
                    row = self.row(seed, experiment, dev_bce)
                    row["config"].update(data_dir=str(source), checkpoint_metric="val_outcome_bce",
                                         uses_fixed_player_statistics=False)
                    analyze._write(directory / "config.json", row["config"])
                    analyze._write(directory / "metrics.json", dict(dev=row["dev"],
                        test=dict(metrics=dict(outcome_bce=test_bce))))
                    analyze._write(directory / "embedding_diagnostics.json", row["diagnostics"])
            original_parquet = pd.read_parquet
            files = []

            def guarded_parquet(path, *args, **kwargs):
                files.append(str(path))
                self.assertEqual(Path(path).name, "train_audit.parquet")
                return original_parquet(path, *args, **kwargs)

            def fake_table(directory):
                seed = int(directory.name.removeprefix("seed_"))
                matrix = np.random.default_rng(seed).normal(size=(10, 8))
                return list(vocabulary), matrix, np.full((10, 8), .02), vocabulary

            with patch.object(analyze, "_embedding_table", side_effect=fake_table), \
                 patch.object(analyze, "_plot", return_value=None), \
                 patch.object(pd, "read_parquet", side_effect=guarded_parquet), \
                 patch.object(np, "load", side_effect=AssertionError("No prediction arrays are allowed")):
                result = analyze.run(root, raw_profiles=root / "missing_profiles.parquet",
                                     min_appearances=1, reference_root=None)
            self.assertEqual(result["run_count"], 6)
            self.assertEqual(len(files), 1)  # Cached training exposure is shared across seeds/configurations.
            summary = analyze._read(result["json"])
            self.assertFalse(summary["test_predictions_read"])
            self.assertFalse(summary["test_performance_used"])
            self.assertEqual(summary["selected"][0]["experiment_name"], "embeddings")
            self.assertEqual(summary["selected"][0]["seed"], 42)
            self.assertEqual(summary["selected"][0]["geometry"]["players"], 10)
            text = Path(result["results"]).read_text()
            self.assertIn("not a causal player rating", text)
            self.assertIn("no player-statistics fallback", text)
            self.assertIn("no 507-feature player statistics", text)

    def test_incomplete_matrix_and_statistics_configs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "chronological/embeddings/seed_42"
            directory.mkdir(parents=True)
            row = self.row(42)
            row["config"].update(data_dir=str(root), checkpoint_metric="val_outcome_bce")
            analyze._write(directory / "config.json", row["config"])
            analyze._write(directory / "metrics.json", dict(dev=row["dev"]))
            analyze._write(directory / "embedding_diagnostics.json", row["diagnostics"])
            analyze._write(root / "matrix.json", dict(seeds=[42, 43, 44], expected_runs=24))
            with self.assertRaisesRegex(ValueError, "every declared fit"):
                analyze._discover(root)
            row["config"]["uses_fixed_player_statistics"] = True
            analyze._write(directory / "config.json", row["config"])
            with self.assertRaisesRegex(ValueError, "fixed player statistics"):
                analyze._discover(root)


if __name__ == "__main__":
    unittest.main()
