"""Check the strict boundary and training-only preprocessing on small fixtures."""
import unittest
import numpy as np
from .prepare import filter_partition,training_preprocessing


class FilteringTests(unittest.TestCase):
    def test_strict_boundary_preserves_order_and_fields(self):
        part=dict(row_indices=np.array([3,1,2,0]),target=np.array([1.,0.,.5,1.]),
                  home_indices=np.arange(20).reshape(4,5),away_indices=np.arange(20,40).reshape(4,5))
        filtered,positions=filter_partition(part,np.array([59.999,60.,60.001,120.]))
        np.testing.assert_array_equal(positions,[0,2])
        for name in part:np.testing.assert_array_equal(filtered[name],part[name][[0,2]])

    def test_excluded_and_heldout_profiles_do_not_fit_scaling(self):
        raw=np.array([[1.,4.],[3.,8.],[999.,-999.],[500.,600.]])
        parts={"train":dict(home_indices=np.array([[0]*5]),away_indices=np.array([[1]*5]))}
        parent=dict(feature_names=["a","b"],binary_features=[])
        values,state=training_preprocessing(raw,parts,parent)
        changed=raw.copy();changed[2:]=[[-1e6,1e6],[1e9,1e9]]
        values2,state2=training_preprocessing(changed,parts,parent)
        self.assertEqual(state,state2)
        self.assertEqual(state["training_profile_indices"],[0,1])
        np.testing.assert_array_equal(values[:2],values2[:2])


if __name__=="__main__":unittest.main()
