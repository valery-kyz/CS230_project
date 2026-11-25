"""Protect comparisons against mismatched original and filtered test rows."""
import unittest
import numpy as np
from .report import align


class MatchedPredictionTests(unittest.TestCase):
    def setUp(self):
        self.old=dict(row_indices=np.array([9,2,7]),target=np.array([1.,0.,.5]),logits=np.array([.2,-.4,.1]))
        self.new=dict(row_indices=np.array([7,9]),target=np.array([.5,1.]),logits=np.array([0.,.3]))

    def test_aligns_by_original_identity_and_filtered_order(self):
        matched=align(self.old,self.new)
        np.testing.assert_array_equal(matched["row_indices"],[7,9])
        np.testing.assert_array_equal(matched["logits"],[.1,.2])

    def test_rejects_changed_target(self):
        with self.assertRaisesRegex(ValueError,"Labels changed"):
            align(self.old,self.new|dict(target=np.array([0.,1.])))

    def test_rejects_new_test_membership(self):
        with self.assertRaisesRegex(ValueError,"membership"):
            align(self.old,self.new|dict(row_indices=np.array([8,9])))


if __name__=="__main__":unittest.main()
