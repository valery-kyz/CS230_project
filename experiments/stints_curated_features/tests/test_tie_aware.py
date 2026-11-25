"""Tie metrics must include actual ties without inventing tie probabilities."""
import unittest

import numpy as np

from experiments.stints_curated_features.tie_aware import predict_classes,score,select_threshold


def logit(p):
    p=np.asarray(p,float)
    return np.log(p/(1-p))


class TieAwareMetricsTests(unittest.TestCase):
    def test_closed_band_boundaries_and_strict_wins(self):
        p=np.array([.399,.4,.5,.6,.601])
        np.testing.assert_array_equal(predict_classes(p,.1),[0,1,1,1,2])

    def test_actual_ties_change_denominator_and_precision_can_be_undefined(self):
        measured=score(logit([.8,.2,.51]),np.array([1.,0.,.5]),0.)
        self.assertEqual(measured["original_decisive_accuracy"],1.)
        self.assertEqual(measured["all_stint_accuracy"],2/3)
        self.assertEqual(measured["tie_recall"],0.)
        self.assertIsNone(measured["tie_precision"])
        self.assertEqual(measured["actual_class_counts"],[1,1,1])
        fixed=score(logit([.8,.2,.51]),np.array([1.,0.,.5]),.02)
        self.assertEqual(fixed["all_stint_accuracy"],1.)
        self.assertEqual(fixed["tie_recall"],1.)
        self.assertEqual(fixed["tie_precision"],1.)

    def test_always_tie_has_perfect_tie_recall_without_perfect_accuracy(self):
        measured=score(logit([.8,.2,.51]),np.array([1.,0.,.5]),.5)
        self.assertEqual(measured["tie_recall"],1.)
        self.assertEqual(measured["tie_precision"],1/3)
        self.assertEqual(measured["all_stint_accuracy"],1/3)
        self.assertEqual(measured["band_decisive_accuracy"],0.)

    def test_dev_selection_prefers_smallest_equally_accurate_band(self):
        selected=select_threshold([(logit([.49,.5,.51,.9]),np.array([.5,.5,.5,1.]))],np.array([0.,.02,.03]))
        self.assertEqual(selected["tau"],.02)
        self.assertEqual(selected["mean_dev_all_stint_accuracy"],1.)
        zero=select_threshold([(logit([.9,.1]),np.array([1.,0.]))],np.array([0.,.05]))
        self.assertEqual(zero["tau"],0.)


if __name__=="__main__":unittest.main()
