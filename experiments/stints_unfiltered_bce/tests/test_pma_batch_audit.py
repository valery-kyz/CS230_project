"""Counterexample checks for cadence-aware checkpoint audits and jitter math."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.stints_unfiltered_bce.attention_network import StintAttention
from experiments.stints_unfiltered_bce.pma_batch_audit import audit_jitter, audit_run
from experiments.stints_unfiltered_bce.train import metrics, write_json


class BatchAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_jitter_uses_common_optimizer_steps_and_rejects_wrong_statistic(self):
        old = [dict(epoch=str(i), train_bce=str(.7-.001*i), dev_bce=str(.71-.002*i)) for i in range(7)]
        new = [dict(epoch=str(i), optimizer_steps=str(i*83),
                    train_bce=str(.7-.001*i*83/329), dev_bce=str(.71-.002*i*83/329)) for i in range(25)]
        expected = dict(common_update_window_start=658, common_update_window_end=1974,
                        interval_updates=329, observations=5)
        for regime in ("batch256", "batch1024"):
            for split, change in (("train", .001), ("dev", .002)):
                expected[f"{regime}_{split}_change_rms"] = change
                expected[f"{regime}_{split}_change_std"] = 0.
                expected[f"{regime}_{split}_maximum_absolute_change"] = change
        audit_jitter(old, new, 329, expected)
        expected["batch1024_train_change_rms"] = .1
        with self.assertRaisesRegex(ValueError, "Jitter statistic differs"):
            audit_jitter(old, new, 329, expected)

    @staticmethod
    def fixture(path):
        config = dict(model_config=dict(feature_count=507, encoder_hidden_dim=64, embedding_dim=32,
            attention_heads=4, ffn_hidden_dim=64, head_hidden_dims=[64, 32], query_count=4, pooling="pma"),
            epochs=4, batch_size=1024, balanced_batches=True, selection_interval=4, patience=12,
            min_delta=.0001, learning_rate=.001, l2=.001, dropout=0., threads=1, device="cpu", seed=42)
        model = StintAttention(**config["model_config"], dropout=0.)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        hashes = {"train.npz": "training-input-hash", "profiles.npy": "feature-hash"}
        target = np.array([0., 1., .5, 0., 1., .5, 0., 1.], np.float32)
        score = metrics(np.zeros(len(target)), target)
        result = dict(best_epoch=0, last_epoch=4, test_evaluated=False,
            optimizer_steps=4, final_optimizer_steps=4, best_optimizer_steps=0,
            train=dict(model=score), dev=dict(model=score))
        write_json(path / "config.json", dict(training=config, input_sha256=hashes, parameter_count=95298,
            context_features=[], test_used_during_training=False, checkpoint_selection_interval=4))
        write_json(path / "metrics.json", result)
        torch.save(dict(model_config=model.config, state_dict=model.state_dict(), training=config,
                        input_sha256=hashes, epoch=0, optimizer_steps=0), path / "best.pt")
        rows = []
        # Epoch2 has the smallest observed loss but is intentionally ineligible.
        for epoch, dev in enumerate((math.log(2.), .68, .60, .67, .70)):
            rows.append(dict(epoch=epoch, optimizer_steps=epoch, checkpoint_eligible=epoch in (0, 4),
                train_bce=math.log(2.), dev_bce=dev, train_l2_penalty=0., train_objective=math.log(2.),
                train_logit_mean=0., train_logit_std=0., dev_logit_mean=0., dev_logit_std=0.,
                train_mean_prediction=.5, dev_mean_prediction=.5))
        return config, hashes, dict(target=target), rows

    @staticmethod
    def history(path, rows):
        with (path / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_best_checkpoint_ignores_lower_off_cadence_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            config, hashes, train, rows = self.fixture(path)
            self.history(path, rows)
            audited = audit_run(path, config, hashes, train)
            self.assertEqual(audited["metrics"]["best_epoch"], 0)
            self.assertEqual(audited["batches_per_epoch"], 1)

    def test_changed_step_count_or_eligibility_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            config, hashes, train, rows = self.fixture(path)
            for key, value in (("optimizer_steps", 999), ("checkpoint_eligible", True)):
                changed = [dict(row) for row in rows]
                changed[2][key] = value
                self.history(path, changed)
                with self.subTest(field=key), self.assertRaises(ValueError):
                    audit_run(path, config, hashes, train)


if __name__ == "__main__":
    unittest.main()
