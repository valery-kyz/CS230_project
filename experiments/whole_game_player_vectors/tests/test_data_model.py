from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from experiments.stints_outcome_labels.train import configure_runtime, write_json
from experiments.stints_point_auxiliary.trainer import poisson_nll
from experiments.whole_game_player_vectors import data, model
from experiments.whole_game_player_vectors.tests.fixture import make_data


class DataModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = make_data(self.root/"data")
        self.model_config = dict(player_embedding_dim=32, encoder_hidden_dim=8, pooled_dim=4,
                                 scorer_hidden_dim=6, dropout=0.)

    def tearDown(self):
        keras.backend.clear_session()

    def test_minute_weights_train_ids_and_heldout_outcomes_are_separated(self):
        original_load, original_read = np.load, pd.read_parquet
        def guard_load(path, *args, **kwargs):
            self.assertNotEqual(Path(path).name, "test.npz")
            return original_load(path, *args, **kwargs)
        def guard_read(path, *args, **kwargs):
            if Path(path).name == "test_audit.parquet":
                self.assertEqual(kwargs.get("columns"), data.IDENTITY_COLUMNS)
            return original_read(path, *args, **kwargs)
        with patch.object(np, "load", side_effect=guard_load), patch.object(pd, "read_parquet", side_effect=guard_read):
            cache = data.load_cache(self.directory)
        self.assertNotIn("13", cache["vocabulary"])
        self.assertEqual(int(cache["splits"]["dev"].unseen.sum()), 1)
        self.assertEqual(cache["splits"]["train"].features["home_stats"].shape, (6, 7, 507))
        self.assertEqual(cache["splits"]["train"].features["home_weights"][0, 0], np.float32(.2))
        self.assertEqual(set(cache["splits"]["train"].features),
            {"home_stats", "away_stats", "home_ids", "away_ids", "home_weights", "away_weights", "minutes"})

    def test_corrupt_player_minutes_are_rejected(self):
        slots = pd.read_parquet(self.directory/"player_minutes_audit.parquet")
        slots.loc[0, "minutes"] += 1
        slots.to_parquet(self.directory/"player_minutes_audit.parquet", index=False)
        with self.assertRaisesRegex(ValueError, "minutes"):
            data.load_cache(self.directory)

    def test_changed_assignments_and_feature_archives_are_rejected(self):
        audit = pd.read_parquet(self.directory/"dev_audit.parquet")
        audit.loc[0, "source_cohort_index"] = 999
        audit.to_parquet(self.directory/"dev_audit.parquet", index=False)
        with self.assertRaisesRegex(ValueError, "permutation"):
            data.load_cache(self.directory)

    def test_pooling_uses_actual_minute_proportions(self):
        players = tf.constant([[[2., 0.], [0., 4.], [100., 100.]]])
        weights = tf.constant([[3., 1., 0.]])
        np.testing.assert_allclose(model.MinutePool()([players, weights]), [[1.5, 1.]])
        with self.assertRaises(tf.errors.InvalidArgumentError):
            model.MinutePool()([players, tf.zeros_like(weights)])

    def test_shared_32d_vectors_gradients_permutation_padding_and_reload(self):
        configure_runtime(42, 1)
        cache = data.load_cache(self.directory)
        network, probability = model.build_model(13, 7, **self.model_config)
        self.assertEqual(network.get_layer("player_embeddings").get_weights()[0].shape, (13, 32))
        self.assertEqual(network.get_layer("player_encoder").layers[0].kernel.shape[0], 539)
        features = {key:value[:2].copy() for key,value in cache["splits"]["train"].features.items()}
        before = network(features, training=False)
        order = np.array([6, 3, 0, 4, 1, 5, 2])
        shuffled = {key:(value[:, order] if key != "minutes" else value) for key,value in features.items()}
        after = network(shuffled, training=False)
        np.testing.assert_allclose(before["outcome"], after["outcome"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(before["points"], after["points"], rtol=1e-5)
        padded = {key:value.copy() for key,value in features.items()}
        for side in ("home", "away"):
            padded[f"{side}_stats"][:, -1] = np.nan
        np.testing.assert_allclose(before["outcome"], network(padded)["outcome"], rtol=1e-6)
        with tf.GradientTape() as tape:
            output = network(features)
            loss = tf.reduce_mean(poisson_nll(cache["splits"]["train"].target[:2], output["points"]))
        gradient = tape.gradient(loss, network.get_layer("player_embeddings").embeddings)
        self.assertGreater(np.linalg.norm(tf.convert_to_tensor(gradient)), 0.)
        path = self.root/"network.keras"
        network.save(path)
        restored = keras.models.load_model(path)
        np.testing.assert_allclose(before["outcome"], restored(features)["outcome"], rtol=1e-6)
        score_model = model.inference_model(restored)
        np.testing.assert_allclose(score_model({k:v for k,v in features.items() if k != "minutes"}), before["outcome"], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
