"""Independent mapped-key and preprocessing arithmetic checks."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from project.data_pipeline.features import fit_preprocessor, transform
from experiments.stints_regular_season_features.verify import _check_build_fingerprints, _manual_vectors, _mapped_keys


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.names = ["age", "has_season_profile", "season_stats_missing_fraction"]
        self.values = np.array([[20., 1., 0.], [30., 1., .5], [np.nan, 0., 1.], [40., 1., 0.]], np.float32)
        self.positions = np.array([0, 1, 2])
        self.state = fit_preprocessor(self.values[self.positions], self.names, ["has_season_profile"],
                                      fixed_ranges={"season_stats_missing_fraction": 1.})

    def test_independent_math_matches_saved_fit_and_transformation(self):
        vectors, rows, report = _manual_vectors(self.values, self.positions, self.names, {}, self.state)
        np.testing.assert_array_equal(vectors, transform(self.values, self.state))
        self.assertEqual(report["saved_state_max_absolute_differences"]["scales"], 0.)
        self.assertEqual(len(rows), 3)
        self.assertEqual(vectors[2, 1], 0.)
        self.assertEqual(vectors[2, 2], 1.)

    def test_changed_saved_normalization_is_rejected(self):
        changed = copy.deepcopy(self.state)
        changed["centers"][0] += .1
        with self.assertRaisesRegex(ValueError, "centers differs"):
            _manual_vectors(self.values, self.positions, self.names, {}, changed)

    def test_both_actual_game_phases_map_to_one_regular_profile_key(self):
        audit = pd.DataFrame({"season": ["2025-26", "2025-26"],
                              "season_type": ["Regular Season", "Playoffs"]})
        for side, offset in (("home", 0), ("away", 5)):
            for slot in range(1, 6):
                audit[f"{side}_player_{slot}_id"] = [offset + slot] * 2
        keys = _mapped_keys(audit)
        self.assertEqual(len(keys), 10)
        self.assertTrue(all(phase == "Regular Season" for _, phase, _ in keys))

    def test_build_fingerprints_reject_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "output"
            source.write_bytes(b"source")
            output.write_bytes(b"output")
            build = dict(source_sha256={str(source): hashlib.sha256(b"source").hexdigest()},
                         output_sha256={"output": hashlib.sha256(b"output").hexdigest()})
            self.assertTrue(_check_build_fingerprints(root, build)["source_fingerprints_match_build"])
            output.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                _check_build_fingerprints(root, build)


if __name__ == "__main__":
    unittest.main()
