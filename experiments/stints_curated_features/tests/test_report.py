"""Reporting must preserve choices frozen using dev, including parsimony."""
import copy
import unittest

from experiments.stints_curated_features.report import validate_selection


class CountRecommendationTests(unittest.TestCase):
    def fixture(self):
        policy="chronological_game"
        groups=[dict(policy=policy,feature_count=count,candidate=candidate,dev_bce=dev,test_bce=test)
            for count,candidate,dev,test in (
                (120,"linear_l2_1e-03",.69004,.7000),
                (120,"interaction_mlp",.69005,.6800),
                (180,"linear_l2_1e-03",.69002,.6990),
                (180,"interaction_mlp",.69000,.6790))]
        document=dict(test_used_for_selection=False,parsimony_tolerance=.0001,policies={policy:dict(
            strict_best=dict(feature_count=180,candidate="interaction_mlp"),
            recommended=dict(feature_count=120,candidate="linear_l2_1e-03"),
            linear_penalty_by_count={str(count):dict(candidate="linear_l2_1e-03") for count in (120,180)})})
        return document,groups,dict(policies=[policy],counts=[120,180])

    def test_test_scores_cannot_replace_parsimonious_dev_choice(self):
        document,groups,matrix=self.fixture()
        validate_selection(document,groups,matrix)
        changed=copy.deepcopy(document)
        changed["policies"]["chronological_game"]["recommended"]=dict(feature_count=180,candidate="interaction_mlp")
        with self.assertRaises(ValueError):validate_selection(changed,groups,matrix)

    def test_linear_penalty_must_remain_dev_selected(self):
        document,groups,matrix=self.fixture()
        groups.append(dict(policy="chronological_game",feature_count=120,candidate="linear_l2_1e-02",dev_bce=.69008,test_bce=.6000))
        validate_selection(document,groups,matrix)
        document["policies"]["chronological_game"]["linear_penalty_by_count"]["120"]["candidate"]="linear_l2_1e-02"
        with self.assertRaises(ValueError):validate_selection(document,groups,matrix)


if __name__=="__main__":unittest.main()
