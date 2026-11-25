"""Independent numerical and identity-mutation checks for embedding diagnostics."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_outcome_labels.analyze_embeddings import (
    cosine_neighbors, identity_permutation, pca_geometry, perturb_features,
    position_neighbor_agreement, summarize_perturbations, training_exposure, vector_geometry,
)


class EmbeddingAnalysisTests(unittest.TestCase):
    def test_geometry_measures_initialization_movement_and_norms(self):
        initial = np.array([[0., 0.], [3., 4.], [1., 0.]])
        learned = np.array([[3., 4.], [0., 0.], [1., 2.]])
        result = vector_geometry(learned, initial)
        np.testing.assert_allclose(result["norm"], [5., 0., np.sqrt(5.)])
        np.testing.assert_allclose(result["initial_norm"], [0., 5., 1.])
        np.testing.assert_allclose(result["update_norm"], [5., 5., 2.])
        self.assertTrue(np.isfinite(result["relative_update"]).all())

    def test_pca_uses_only_eligible_rows_and_preserves_rank_one_distances(self):
        vectors = np.array([[-2., 0., 0.], [0., 0., 0.], [2., 0., 0.], [0., 500., 10.]])
        result = pca_geometry(vectors, [True, True, True, False])
        np.testing.assert_allclose(result["center"], [0., 0., 0.])
        self.assertAlmostEqual(result["explained_variance_ratio"][0], 1.)
        self.assertAlmostEqual(result["effective_rank"], 1.)
        self.assertAlmostEqual(abs(result["coordinates"][2, 0] - result["coordinates"][0, 0]), 4.)
        self.assertEqual(result["coordinates"].shape, (4, 2))

    def test_constant_vectors_have_zero_variance_and_zero_effective_rank(self):
        result = pca_geometry(np.ones((4, 3)))
        np.testing.assert_array_equal(result["coordinates"], np.zeros((4, 2)))
        self.assertEqual(result["effective_rank"], 0.)
        self.assertTrue(np.isfinite(result["explained_variance_ratio"]).all())

    def test_cosine_neighbors_exclude_self_zero_and_sparse_players(self):
        vectors = np.array([[1., 0.], [2., .1], [-1., 0.], [0., 0.], [1., .01]])
        neighbors = cosine_neighbors(vectors, [True, True, True, True, False], 3)
        self.assertEqual(neighbors[0][0][0], 1)
        self.assertNotIn(3, neighbors)
        self.assertNotIn(4, neighbors)
        self.assertTrue(all(index != neighbor and neighbor not in {3, 4}
                            for index, rows in neighbors.items() for neighbor, _ in rows))

    def test_mask_and_shuffle_touch_only_ids_and_keep_oov_zero(self):
        features = dict(home_ids=np.array([[0, 1, 2, 3, 4]], np.int32),
                        away_ids=np.array([[5, 4, 3, 2, 1]], np.int32),
                        home_stats=np.ones((1, 5, 3), np.float32),
                        away_stats=np.zeros((1, 5, 3), np.float32), minutes=np.array([[2.]], np.float32))
        original = {name: value.copy() for name, value in features.items()}
        masked = perturb_features(features, "masked")
        permutation = identity_permutation(6)
        shuffled = perturb_features(features, "shuffled", permutation)
        self.assertEqual(permutation[0], 0)
        np.testing.assert_array_equal(np.sort(permutation), np.arange(6))
        np.testing.assert_array_equal(identity_permutation(6), permutation)
        np.testing.assert_array_equal(masked["home_ids"], np.zeros((1, 5)))
        np.testing.assert_array_equal(masked["away_ids"], np.zeros((1, 5)))
        np.testing.assert_array_equal(shuffled["home_ids"], permutation[original["home_ids"]])
        np.testing.assert_array_equal(shuffled["away_ids"], permutation[original["away_ids"]])
        for name in ("home_stats", "away_stats", "minutes"):
            self.assertIs(masked[name], features[name])
            self.assertIs(shuffled[name], features[name])
        for name in features:
            np.testing.assert_array_equal(features[name], original[name])
        with self.assertRaises(ValueError):
            perturb_features(features, "shuffled", np.array([0, 1, 1, 2, 3, 4]))

    def test_training_exposure_counts_player_slots_and_minutes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            audit = pd.DataFrame(dict(duration_seconds=[60., 120.]))
            vocabulary = {str(player): player for player in range(1, 11)}
            for side, offset in (("home", 0), ("away", 5)):
                for slot in range(1, 6):
                    audit[f"{side}_player_{slot}_id"] = offset + slot
            audit.to_parquet(directory / "train_audit.parquet")
            result = training_exposure(directory, vocabulary)
            self.assertEqual(len(result), 10)
            self.assertEqual(result["1"], dict(appearances=2, minutes=3.))
            self.assertEqual(result["10"], dict(appearances=2, minutes=3.))

    def test_shuffle_summary_averages_metrics_without_ensembling_predictions(self):
        records = [dict(metrics=dict(examples=10, non_tied_examples=8, tied_examples=2,
                                     outcome_bce=bce, non_tie_accuracy=accuracy),
                        mean_absolute_score_change=change, maximum_absolute_score_change=2 * change,
                        decision_flip_fraction=change)
                   for bce, accuracy, change in ((.7, .5, .1), (.8, .75, .2))]
        result = summarize_perturbations(records)
        self.assertAlmostEqual(result["metrics"]["outcome_bce"], .75)
        self.assertAlmostEqual(result["metrics"]["non_tie_accuracy"], .625)
        self.assertEqual(result["metrics"]["examples"], 10)
        self.assertAlmostEqual(result["mean_absolute_score_change"], .15)
        self.assertEqual(result["metric_ranges"]["outcome_bce"], {"min": .7, "max": .8})

    def test_position_neighbor_baseline_uses_same_known_eligible_cohort(self):
        neighbors = {0: [(1, .9)], 1: [(0, .9)], 2: [(0, .1)], 3: [(0, 0.)]}
        result = position_neighbor_agreement(neighbors, ["G", "G", "C", "Unknown"])
        self.assertEqual(result["comparisons"], 3)
        self.assertAlmostEqual(result["observed"], 2 / 3)
        self.assertAlmostEqual(result["random_same_cohort_baseline"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
