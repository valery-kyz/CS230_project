"""Audited source-unit corrections apply to legacy and newly collected profiles."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from project.data_pipeline.features import CLEANING_POLICY, CLEANING_VERSION, clean_profiles
from project.download.catalog import correct_feature_descriptor, feature_descriptor


def legacy_descriptor(family, metric, *, kind="count", unit="per_game"):
    return dict(family=family, metric=metric, kind=kind, unit=unit, per_mode="PerGame",
                exposure_games_column=f"{family}_GP", exposure_minutes_column=f"{family}_MIN",
                exposure_minutes_formula="games_times_minutes")


class FeatureSemanticsTests(unittest.TestCase):
    def test_mixed_case_signed_rating_is_preserved_with_legacy_metadata(self):
        name = "advanced_sp_work_NET_RATING"
        metadata = {name: legacy_descriptor("advanced", "sp_work_NET_RATING")}
        original = copy.deepcopy(metadata)
        frame = pd.DataFrame({name: [-9.1, 5.0, -12.6],
                              "advanced_GP": [10, 1, 0], "advanced_MIN": [10.0, 10.0, 40.0]})
        cleaned = clean_profiles(frame, [name], metadata)
        self.assertEqual(cleaned[name].iloc[0], -9.1)
        self.assertTrue(cleaned[name].iloc[1:].isna().all())
        self.assertEqual(metadata, original)

    def test_all_sp_work_rates_obey_minimum_exposure(self):
        for metric in ("sp_work_OFF_RATING", "sp_work_DEF_RATING",
                       "sp_work_NET_RATING", "sp_work_PACE"):
            with self.subTest(metric=metric):
                name = f"advanced_{metric}"
                metadata = {name: legacy_descriptor("advanced", metric)}
                frame = pd.DataFrame({name: [100.0, 100.0],
                                      "advanced_GP": [3, 1], "advanced_MIN": [10.0, 10.0]})
                result = clean_profiles(frame, [name], metadata)[name]
                self.assertEqual(result.iloc[0], 100.0)
                self.assertTrue(np.isnan(result.iloc[1]))

    def test_points_per_event_above_one_survive_stale_fraction_metadata(self):
        fields = (("track_drives", "DRIVE_PTS_PCT"),
                  ("track_elbowtouch", "ELBOW_TOUCH_PTS_PCT"),
                  ("track_posttouch", "POST_TOUCH_PTS_PCT"),
                  ("track_painttouch", "PAINT_TOUCH_PTS_PCT"))
        for family, metric in fields:
            with self.subTest(family=family):
                name = f"{family}_{metric}"
                metadata = {name: legacy_descriptor(family, metric, kind="percentage", unit="fraction")}
                frame = pd.DataFrame({name: [2.0, 1.1, -0.1],
                                      f"{family}_GP": [10, 1, 10],
                                      f"{family}_MIN": [10.0, 10.0, 10.0]})
                result = clean_profiles(frame, [name], metadata)[name]
                self.assertEqual(result.iloc[0], 2.0)
                self.assertTrue(result.iloc[1:].isna().all())

    def test_effective_fg_bound_does_not_relax_ordinary_percentage_bound(self):
        effective, ordinary = "track_efficiency_EFF_FG_PCT", "base_pg_FG_PCT"
        frame = pd.DataFrame({effective: [1.25, 1.5, 1.51, -0.1],
                              ordinary: [1.25, 0.5, 1.0, 0.0],
                              "track_efficiency_GP": [10] * 4,
                              "track_efficiency_MIN": [10.0] * 4,
                              "base_pg_GP": [10] * 4, "base_pg_MIN": [10.0] * 4})
        metadata = {
            effective: legacy_descriptor("track_efficiency", "EFF_FG_PCT", kind="percentage", unit="fraction"),
            ordinary: legacy_descriptor("base_pg", "FG_PCT", kind="percentage", unit="fraction"),
        }
        result = clean_profiles(frame, [effective, ordinary], metadata)
        np.testing.assert_allclose(result[effective].iloc[:2], [1.25, 1.5])
        self.assertTrue(result[effective].iloc[2:].isna().all())
        self.assertTrue(np.isnan(result[ordinary].iloc[0]))
        np.testing.assert_allclose(result[ordinary].iloc[1:], [0.5, 1.0, 0.0])

    def test_new_descriptors_preserve_source_names_and_match_legacy_corrections(self):
        cases = (("advanced", "sp_work_NET_RATING", "points_per_100_possessions"),
                 ("advanced", "sp_work_PACE", "possessions_per_48_minutes"),
                 ("track_drives", "DRIVE_PTS_PCT", "points_per_drive"),
                 ("track_elbowtouch", "ELBOW_TOUCH_PTS_PCT", "points_per_touch"),
                 ("track_posttouch", "POST_TOUCH_PTS_PCT", "points_per_touch"),
                 ("track_painttouch", "PAINT_TOUCH_PTS_PCT", "points_per_touch"))
        for family, metric, unit in cases:
            with self.subTest(metric=metric):
                query = SimpleNamespace(family=family, prefix=family,
                                        group="core" if family == "advanced" else "tracking",
                                        endpoint="example", parameters={"PerMode": "PerGame"})
                descriptor = feature_descriptor(query, metric, ["GP", "MIN", metric])
                self.assertEqual(descriptor["metric"], metric)
                self.assertEqual((descriptor["kind"], descriptor["unit"]), ("rate", unit))
                self.assertEqual(correct_feature_descriptor(descriptor), descriptor)
        self.assertEqual((CLEANING_VERSION, CLEANING_POLICY), (2, "profiles_v2"))


if __name__ == "__main__":
    unittest.main()
