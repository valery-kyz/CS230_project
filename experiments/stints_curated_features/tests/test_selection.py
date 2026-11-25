"""Meaning, denominator and leakage checks for frozen player-feature selection."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from experiments.stints_curated_features import selection as s


class SelectionTests(unittest.TestCase):
    def test_annual_counts_are_not_multiplied_by_games_twice(self):
        source=pd.DataFrame({"advanced_FGA":[100.,200.],"advanced_GP":[10.,20.],
                             "base_pg_FGA":[5.,6.],"base_pg_GP":[10.,20.]})
        info=dict(family="advanced",metric="EFG_PCT",exposure_games_column="advanced_GP")
        values,formula=s.opportunity("advanced_EFG_PCT",info,source,{"advanced_FGA":dict(unit="count")})
        np.testing.assert_array_equal(values,[100.,200.])
        self.assertIn("already",formula)
        values,_=s.opportunity("base_pg_FG_PCT",dict(family="base_pg",metric="FG_PCT",exposure_games_column="base_pg_GP"),source,{"base_pg_FGA":dict(unit="per_game",exposure_games_column="base_pg_GP")})
        np.testing.assert_array_equal(values,[50.,120.])

    def test_source_unit_and_context_definitions(self):
        info=s.correct_feature_descriptor(dict(family="track_drives",metric="DRIVE_PTS_PCT",kind="percentage",unit="fraction"))
        self.assertEqual(info["unit"],"points_per_drive")
        self.assertIn("scoring rate",s.definition("track_drives_DRIVE_PTS_PCT",info))
        baseline=s.definition("ptdef_3_pointers_NS_FG3_PCT",dict(family="ptdef_3_pointers",metric="NS_FG3_PCT",unit="fraction"))
        self.assertIn("opponents' normal",baseline)
        self.assertIn("592",s.definition("season_stats_missing_fraction",{}))

    def test_frozen_sets_have_variance_reliability_and_no_identities(self):
        manifest=s.read_json(s.OUTPUT/"feature_sets.json")
        audit={row["feature"]:row for row in s.read_json(s.OUTPUT/"candidate_audit.json")}
        self.assertEqual(manifest["feature_sets"]["120"],manifest["feature_sets"]["180"][:120])
        for size in ("120","180","507"):
            names=manifest["feature_sets"][size]
            self.assertEqual(len(names),int(size));self.assertEqual(len(set(names)),len(names))
        self.assertEqual(manifest["feature_sets"]["507"],manifest["original_feature_names"])
        selected=set(manifest["feature_sets"]["180"])
        for members in manifest["predeclared_identity_groups"]:
            self.assertFalse(set(members)<=selected,members)
        for name in selected:
            row=audit[name]
            self.assertFalse(row["predeclared_flag"])
            self.assertGreaterEqual(row["training_profile_coverage"],.9)
            self.assertGreater(row["observed_variance"],0.)
            self.assertGreater(row["clipped_variance"],0.)
            if row["kind"]=="percentage" and row["approximate_median_annual_opportunities"] is not None:
                self.assertGreaterEqual(row["approximate_median_annual_opportunities"],30)
            self.assertTrue(row["definition"] and row["complementarity_cue"])

    def test_reference_uses_only_training_profiles_and_removes_correlation_aliases(self):
        manifest=s.read_json(s.OUTPUT/"feature_sets.json")
        reference=s.PARENT/"chronological_game/seed_42"
        with np.load(reference/"train.npz",allow_pickle=False) as archive:
            expected=np.unique(np.concatenate([archive[name].ravel() for name in ("home_indices","away_indices")]))
        np.testing.assert_array_equal(manifest["reference_training_profile_indices"],expected)
        self.assertFalse(manifest["feature_selection_uses_outcomes"])
        self.assertFalse(manifest["dev_opened"] or manifest["test_opened"])
        names=manifest["feature_sets"]["180"]
        indices=[manifest["original_feature_names"].index(name) for name in names]
        raw=np.load(s.PARENT/"chronological_game/raw_profiles.npy")[expected][:,indices]
        normalized=np.load(reference/"profiles.npy")[expected][:,indices]
        for values in (raw,normalized):
            correlations=pd.DataFrame(values).corr(min_periods=100).to_numpy()
            upper=np.abs(correlations[np.triu_indices(len(names),1)])
            self.assertLess(float(np.nanmax(upper)),.98)
        for path,checksum in manifest["source_sha256"].items():
            self.assertEqual(s.digest(Path(path)),checksum)


if __name__=="__main__":unittest.main()
