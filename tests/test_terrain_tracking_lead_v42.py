# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from training_public import terrain_tracking_lead_v42 as v42

class TrackingLeadTest(unittest.TestCase):
    def test_bound_sign_and_contact(self):
        q=np.zeros(12);prior=np.ones(12);nom=np.ones(12)
        nom[1]=-1.;prior[2]=.01
        result=v42.correction(nom,prior,q,np.array([10.,0.,10.,0.]))
        self.assertEqual(result[1],0.);self.assertEqual(result[2],0.)
        np.testing.assert_equal(result[3:6],0.);np.testing.assert_equal(result[9:],0.)
        self.assertGreater(result[0],0.)
        self.assertLessEqual(np.max(np.abs(result)),v42.CFG['cap_rad'])
        np.testing.assert_allclose(result[6:9],v42.CFG['cap_rad'])

    def test_independent_layouts(self):
        seeds=[set(x for z in s.values() for x in z) for s in v42.SEEDS.values()]
        self.assertFalse(seeds[0]&seeds[1])
        self.assertEqual(v42.Lead('control').diag()['active'],0)

if __name__=='__main__':
    unittest.main()
