"""Guard meaningful pairing and optimizer-update accounting across batches."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stints_game_split_vq32 import compare_batches as comparison


def matrix(batch):
    return dict(config=dict(batch_size=batch,learning_rate=.001,patience=12),
        policies=list(comparison.report.POLICIES),stages=list(comparison.report.STAGES),seeds=[42,43,44],
        data_dir="/same/data",data_sha256={"train.npz":"hash"},split_unit="whole_game",
        feature_timing="previous_season_regular_season",profile_count=32,profile_width=32,
        source_stints=120086,games=3930)


class BatchComparisonTests(unittest.TestCase):
    def test_model_dimensions_support_both_trainer_record_contracts(self):
        dimensions = dict(feature_count=507,embedding_dim=32)
        nested = dict(training=dict(model_config=dimensions))
        top_level = dict(training={},model_config=dimensions)
        self.assertEqual(comparison.model_configuration(nested),comparison.model_configuration(top_level))
        with self.assertRaisesRegex(ValueError,"Missing recorded model"):
            comparison.model_configuration(dict(training={}))

    def test_pairing_rejects_hidden_optimizer_or_split_changes(self):
        first,second = matrix(256),matrix(1024)
        comparison.validate_matrices(first,second)
        second["config"]["learning_rate"] = .0001
        with self.assertRaisesRegex(ValueError,"settings differ"):
            comparison.validate_matrices(first,second)
        second = matrix(1024)
        second["data_sha256"] = {"train.npz":"different"}
        with self.assertRaisesRegex(ValueError,"data_sha256"):
            comparison.validate_matrices(first,second)

    def test_update_accounting_includes_smaller_final_batch(self):
        row = dict(policy="random_game",seed=42,stage="mean",diagnostics=None,
            measured=dict(best_epoch=1),history=pd.DataFrame(dict(epoch=[0,1,2],optimizer_steps=[0,3,6])),
            scores=dict(train=dict(bce=.68),dev=dict(bce=.69)))
        summary = dict(counts=dict(train=dict(examples=2050)))
        measured = comparison.fit_record(row,summary,1024)
        self.assertEqual(measured["updates_per_epoch"],3)
        self.assertEqual(measured["selected_optimizer_steps"],3)
        self.assertEqual(measured["last_optimizer_steps"],6)
        row["history"].loc[2,"optimizer_steps"] = 5
        with self.assertRaisesRegex(ValueError,"optimizer steps disagree"):
            comparison.fit_record(row,summary,1024)

    def test_matching_targets_are_required_even_when_row_ids_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            first,second = [Path(temporary)/name for name in ("256","1024")]
            first.mkdir()
            second.mkdir()
            values = dict(row_indices=np.array([1,7,12]),target=np.array([0.,.5,1.]))
            np.savez_compressed(first/"test_predictions.npz",**values)
            np.savez_compressed(second/"test_predictions.npz",**values)
            comparison.assert_test_alignment(first,second)
            values["target"] = np.array([1.,.5,0.])
            np.savez_compressed(second/"test_predictions.npz",**values)
            with self.assertRaisesRegex(ValueError,"different test rows or targets"):
                comparison.assert_test_alignment(first,second)


if __name__ == "__main__":
    unittest.main()
