# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
from training_public.support_v02 import T,S
from training_public.support_v02_robust import DIMS,GROUPS,load_weights,robust_features,probabilities

class RobustTests(unittest.TestCase):
    def test_groups_disjoint(self):
        all_seeds=sum(GROUPS.values(),[])
        self.assertEqual(len(set(all_seeds)),len(all_seeds))
        self.assertTrue(set(all_seeds).isdisjoint(set(range(510,522))|set(range(610,614))|set(range(710,716))|set(range(810,816))))
    def test_shape(self):
        d=np.zeros((2,3,len(T),len(S),2),np.float32)
        l=np.zeros((2,72,2),np.float32);ref=np.zeros((2,2),np.float32)
        x=robust_features(d,l,ref)
        self.assertEqual(x.shape,(2,3,DIMS));self.assertTrue(np.isfinite(x).all())
        root=Path(__file__).resolve().parents[1]
        model,mean,std=load_weights(root/"models/support_v02_robust_weights.npz")
        p=probabilities(model,x,mean,std)
        self.assertEqual(p.shape,(2,3,3));np.testing.assert_allclose(p.sum(-1),np.ones((2,3)),rtol=1e-6)
if __name__=="__main__":unittest.main()
