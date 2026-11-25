"""Checks for random game loading, additive fitting and frozen test inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled import run
from whole_game.models import win_experiment


def fixture(folder, split="train", *, offset=0):
    n, p, f = 4, 2, 507
    arrays = dict(home=np.zeros((n, p, f), np.float32), away=np.zeros((n, p, f), np.float32),
        home_weights=np.full((n, p), .5, np.float32), away_weights=np.full((n, p), .5, np.float32),
        score=np.array([1, -2, 3, -4], np.float32))
    arrays["home"][:, :, 0] = np.arange(n)[:, None]
    for key in run.GRAPHS:
        arrays[key] = np.ones((n, p, p), np.float32)
    indices = np.array([3, 1, 2, 0], np.int64) + offset
    # Nonchronological order is deliberate: source order must remain attached.
    audit = pd.DataFrame(dict(array_index=np.arange(n), game_id=[f"game{offset+i}" for i in range(n)],
        split=split, source_cohort_index=indices,
        game_date=pd.to_datetime(["2026-02-01", "2023-11-01", "2025-01-01", "2024-01-01"]),
        home_points=np.array([101, 98, 103, 96]), away_points=np.full(n, 100)))
    np.savez(folder / f"{split}.npz", **arrays)
    np.save(folder / f"{split}_source_indices.npy", indices, allow_pickle=False)
    audit.to_parquet(folder / f"{split}_audit.parquet", index=False)
    return arrays, audit, indices


class ShuffledRunnerTests(unittest.TestCase):
    def test_neural_controls_match_original_probability_experiment(self):
        self.assertEqual(run.SETTINGS, win_experiment.COMMON)
        expected = dict(mean_pool=17194, cross_minutes=43714, set_fixed_minutes=38114, cross_coplay=43714)
        for variant, count in expected.items():
            model = run.new_model(variant, np.array([-3., 2., 1., -1.]))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_loader_preserves_random_game_order_and_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            arrays, audit, indices = fixture(folder)
            data = run.load_split(folder, "train")
            self.assertEqual(len(data), 4)
            self.assertTrue(np.array_equal(data.source_indices, indices))
            self.assertTrue(np.array_equal(data.audit.game_id, audit.game_id))
            self.assertTrue(np.array_equal(data.home, arrays["home"]))
            self.assertFalse(data.audit.game_date.is_monotonic_increasing)
            limited = run.load_split(folder, "train", limit=2)
            self.assertTrue(np.array_equal(limited.source_indices, indices[:2]))
            self.assertTrue(np.array_equal(limited.score, arrays["score"][:2]))

    def test_loader_rejects_detached_source_rows_and_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            arrays, audit, indices = fixture(folder)
            np.save(folder / "train_source_indices.npy", indices[::-1])
            with self.assertRaisesRegex(ValueError, "alignment"):
                run.load_split(folder, "train")
            np.save(folder / "train_source_indices.npy", indices)
            arrays["score"][0] = -1
            np.savez(folder / "train.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "margins"):
                run.load_split(folder, "train")

    def test_disjoint_rejects_shared_games(self):
        a = run.GameData(dict(score=np.ones(2)), pd.DataFrame(dict(game_id=["a", "b"])), np.array([0, 1]))
        b = run.GameData(dict(score=np.ones(2)), pd.DataFrame(dict(game_id=["b", "c"])), np.array([1, 2]))
        with self.assertRaisesRegex(ValueError, "cross partitions"):
            run.disjoint(dict(train=a, dev=b))

    def test_logistic_bias_recovers_training_prior_without_penalty(self):
        x = np.zeros((8, 3))
        y = np.array([1., 1., 1., 1., 1., 1., -1., -1.])
        weight, bias, gradient = run.fit_logistic(x, y, penalty=100.)
        np.testing.assert_array_equal(weight, np.zeros(3))
        self.assertAlmostEqual(bias, np.log(3), places=8)
        self.assertLess(gradient, 1e-8)

    def test_baselines_fit_training_inputs_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            fixture(folder, "train", offset=0)
            fixture(folder, "dev", offset=10)
            train = run.load_split(folder, "train")
            dev = run.load_split(folder, "dev")
            expected = run.margin_api.roster_difference(train)
            zero = np.zeros(507)
            with mock.patch.object(run, "load_split", side_effect=[train, dev]) as loader, \
                    mock.patch.object(run, "fit_ridge", return_value=(zero, 0.)) as ridge, \
                    mock.patch.object(run, "fit_logistic", return_value=(zero, 0., 0.)) as logistic:
                rows = run.fit_baselines(folder, folder / "models", seed=42)
            self.assertEqual([v.args[1] for v in loader.call_args_list], ["train", "dev"])
            np.testing.assert_array_equal(ridge.call_args.args[0], expected)
            np.testing.assert_array_equal(ridge.call_args.args[1], train.score)
            np.testing.assert_array_equal(logistic.call_args.args[0], expected)
            np.testing.assert_array_equal(logistic.call_args.args[1], train.score)
            self.assertEqual({row["variant"] for row in rows}, {"ridge", "logistic"})
            self.assertTrue(all(set(row["splits"]) == {"train", "dev"} for row in rows))

    def test_freeze_protects_selected_weights_and_training_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            rows = []
            for variant in ["mean_pool", "ridge"]:
                folder = output / variant
                folder.mkdir()
                names = ["config.json", "metrics.json", "train_predictions.npz", "dev_predictions.npz"]
                names += ["best.pt", "history.json", "invariance_checks.json"] if variant == "mean_pool" else ["best.npz"]
                for name in names:
                    (folder / name).write_bytes(name.encode())
                rows.append(dict(variant=variant, directory=str(folder)))
            run.freeze(output, rows)
            run.check_frozen(output)
            marker = json.loads((output / "frozen_models.json").read_text())
            self.assertEqual(marker["runs"], 2)
            self.assertFalse(marker["test_inference_started"])
            (output / "mean_pool" / "best.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen model artifact changed"):
                run.check_frozen(output)

    def test_summary_requires_all_model_seed_pairs(self):
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            run.summarize([], [42, 43, 44])


if __name__ == "__main__":
    unittest.main()
