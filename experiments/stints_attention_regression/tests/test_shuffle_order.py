"""Epoch reshuffling preserves every row and all aligned stint information."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stints_attention_regression.data import StintSplit
from experiments.stints_attention_regression import train
from experiments.stints_attention_regression.train import make_dataset, validate_config


class ShuffleOrderTests(unittest.TestCase):
    def setUp(self):
        row = np.arange(32, dtype=np.float32)
        home = np.broadcast_to(row[:, None, None], (32, 5, 3)).copy()
        self.split = StintSplit(
            features=dict(home=home, away=-home,
                          context=np.column_stack((row / 20., row / 100.)).astype(np.float32)),
            target=(2 * row - 31).reshape(-1, 1),
            metadata=dict(duration_seconds=row + 1,
                          start_period=np.ones(32, np.float32),
                          start_seconds_remaining=720 - row,
                          start_score_margin=row - 16,
                          starters_on_court=row % 11),
            game_ids=np.array([f"game_{index}" for index in range(32)]),
            dates=np.datetime64("2021-01-01") + np.arange(32),
            stint_ids=np.array([f"stint_{index}" for index in range(32)]),
            split="train",
        )

    def read_epoch(self, dataset):
        order, batch_sizes = [], []
        for features, targets in dataset.as_numpy_iterator():
            index = features["home"][:, 0, 0].astype(int)
            order.extend(index.tolist())
            batch_sizes.append(len(index))
            for key, original in self.split.features.items():
                np.testing.assert_array_equal(features[key], original[index])
            np.testing.assert_array_equal(targets["margin"], self.split.target[index])
            for key, original in self.split.metadata.items():
                np.testing.assert_array_equal(targets[key], original[index])
        return np.asarray(order), batch_sizes

    def test_each_epoch_reshuffles_every_row_without_losing_alignment(self):
        dataset = make_dataset(self.split, 7, shuffle=True, seed=42)
        first, first_sizes = self.read_epoch(dataset)
        second, second_sizes = self.read_epoch(dataset)
        np.testing.assert_array_equal(np.sort(first), np.arange(32))
        np.testing.assert_array_equal(np.sort(second), np.arange(32))
        self.assertFalse(np.array_equal(first, np.arange(32)))
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(first_sizes, [7, 7, 7, 7, 4])
        self.assertEqual(second_sizes, first_sizes)

    def test_shuffle_seed_reproduces_epoch_sequence(self):
        first_dataset = make_dataset(self.split, 7, shuffle=True, seed=42)
        second_dataset = make_dataset(self.split, 7, shuffle=True, seed=42)
        first_sequence = [self.read_epoch(first_dataset)[0] for _ in range(2)]
        second_sequence = [self.read_epoch(second_dataset)[0] for _ in range(2)]
        for first, second in zip(first_sequence, second_sequence):
            np.testing.assert_array_equal(first, second)
        different_seed = make_dataset(self.split, 7, shuffle=True, seed=43)
        self.assertFalse(np.array_equal(first_sequence[0], self.read_epoch(different_seed)[0]))

    def test_validation_order_remains_chronological_on_every_pass(self):
        dataset = make_dataset(self.split, 7, shuffle=False, seed=42)
        for _ in range(2):
            order, sizes = self.read_epoch(dataset)
            np.testing.assert_array_equal(order, np.arange(32))
            self.assertEqual(sizes, [7, 7, 7, 7, 4])

    def test_once_shuffled_archive_order_is_preserved_without_epoch_reshuffling(self):
        source_order = np.random.default_rng(43).permutation(len(self.split))
        shuffled = replace(
            self.split,
            features={key: value[source_order] for key, value in self.split.features.items()},
            target=self.split.target[source_order],
            metadata={key: value[source_order] for key, value in self.split.metadata.items()},
            game_ids=self.split.game_ids[source_order], dates=self.split.dates[source_order],
            stint_ids=self.split.stint_ids[source_order],
        )
        config = validate_config({"shuffle_each_epoch": False})
        dataset = make_dataset(shuffled, 7, shuffle=config["shuffle_each_epoch"], seed=99)
        for _ in range(2):
            order, sizes = self.read_epoch(dataset)
            np.testing.assert_array_equal(order, source_order)
            self.assertEqual(sizes, [7, 7, 7, 7, 4])
        self.assertFalse(np.array_equal(source_order, np.arange(32)))

    def test_epoch_shuffle_configuration_requires_a_boolean(self):
        self.assertIs(validate_config({})["shuffle_each_epoch"], True)
        for value in (True, False):
            self.assertIs(validate_config({"shuffle_each_epoch": value})["shuffle_each_epoch"], value)
        for invalid in (0, 1, None, "false"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "shuffle_each_epoch"):
                validate_config({"shuffle_each_epoch": invalid})

    def test_shuffle_seed_can_change_without_changing_model_seed(self):
        for shuffle_seed in (None, 43):
            with self.subTest(shuffle_seed=shuffle_seed):
                config = validate_config({"seed": 42, "shuffle_seed": shuffle_seed})
                self.assertEqual(config["seed"], 42)
                self.assertEqual(config["shuffle_seed"], shuffle_seed)
        for invalid in (-1, True, 0.5, "43"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "shuffle_seed"):
                validate_config({"shuffle_seed": invalid})

    def test_once_shuffled_training_rejects_epoch_reshuffling_before_runtime_or_tensor_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, output = root / "prepared", root / "run"
            directory.mkdir()
            (directory / "summary.json").write_text(json.dumps({"split_policy": "random_stint_once"}))
            with patch.object(train, "configure_runtime") as configure, \
                    patch.object(train, "load_split", side_effect=RuntimeError("tensor loading reached")) as load:
                with self.assertRaisesRegex(ValueError, "no-shuffle-each-epoch"):
                    train.run(directory, output, {"shuffle_each_epoch": True})
                configure.assert_not_called()
                load.assert_not_called()
                self.assertFalse(output.exists())
                # With the explicit fixed-order option, execution can proceed
                # to the loader; no full prepared tensors are needed here.
                with self.assertRaisesRegex(RuntimeError, "tensor loading reached"):
                    train.run(directory, output, {"shuffle_each_epoch": False})
                configure.assert_called_once()
                load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
