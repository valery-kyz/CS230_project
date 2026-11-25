"""Saved-evidence checks for the whole-game split comparison report."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_game_split_vq32 import report
from experiments.stints_unfiltered_bce.train import digest, write_json


class ReportEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_history_requires_best_eligible_dev_checkpoint(self):
        pd.DataFrame(dict(epoch=[0, 1, 2], train_bce=[.69, .68, .67],
                          dev_bce=[.69, .685, .688])).to_csv(self.directory / "history.csv", index=False)
        measured = dict(best_epoch=1, train=dict(model=dict(bce=.68)), dev=dict(model=dict(bce=.685)))
        self.assertEqual(len(report._history(self.directory, measured)), 3)
        measured["best_epoch"] = 2
        with self.assertRaisesRegex(ValueError, "best eligible dev epoch"):
            report._history(self.directory, measured)

    def test_test_alignment_checks_target_as_well_as_row_identity(self):
        target = np.array([0., .5, 1.], np.float32)
        rows = np.array([5, 12, 27], np.int64)
        np.savez_compressed(self.directory / "test_predictions.npz", row_indices=rows,
                            target=target, logits=np.array([-.2, 0., .3]))
        self.assertEqual(report._verify_predictions(self.directory, rows, target)[2]["examples"], 3)
        changed = target.copy()
        changed[0] = 1
        with self.assertRaisesRegex(ValueError, "Test rows or targets differ"):
            report._verify_predictions(self.directory, rows, changed)

    def test_freeze_requires_config_and_checkpoint_and_unchanged_hashes(self):
        fit = self.directory / "fit"
        fit.mkdir()
        (fit / "best.pt").write_bytes(b"checkpoint")
        write_json(fit / "config.json", dict(checkpoint_metric="dev_bce"))
        files = {str(path): digest(path) for path in (fit / "best.pt", fit / "config.json")}
        write_json(self.directory / "frozen_models.json", dict(all_models_frozen_before_test=True, files_sha256=files))
        report._frozen(self.directory, [fit])
        (fit / "best.pt").write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
            report._frozen(self.directory, [fit])

    def test_selection_matches_pretest_dev_ranking_not_test_scores(self):
        groups = [dict(policy=policy, stage=stage, dev_bce_mean=.68 + index*.001,
                       test_bce_mean=.69 - index*.001)
                  for policy in report.POLICIES for index, stage in enumerate(report.POOLING)]
        write_json(self.directory / "dev_selection.json", dict(policies={
            policy: dict(selected_stage="mean") for policy in report.POLICIES}))
        self.assertEqual(report._selection(self.directory, groups), dict.fromkeys(report.POLICIES, "mean"))
        groups[0]["dev_bce_mean"] = .7
        with self.assertRaisesRegex(ValueError, "Pre-test dev selection"):
            report._selection(self.directory, groups)


if __name__ == "__main__":
    unittest.main()
