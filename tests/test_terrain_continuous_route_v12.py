# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from training_public.terrain_continuous_route_v12 import CONFIG,GOAL,simplify,v10,v9
class ContinuousRouteTests(unittest.TestCase):
    def test_original_geometry_simplify(self):
        p=np.array([0.,0.]);a=v10.blocked_map(.35,.235,.54,boxes=v9.BOXES)
        raw=v10.route(p,GOAL,a);q=simplify(p,raw,a)
        self.assertGreater(len(q),0);self.assertLess(len(q),len(raw))
        for z in q:
            self.assertTrue(v10.clear(p,z,a));p=z
        self.assertLess(np.linalg.norm(p-GOAL),.06)
    def test_empty(self):self.assertEqual(simplify(np.zeros(2),[],np.zeros((2,2))),[])
    def test_seeds(self):
        c=json.loads(CONFIG.read_text());sets=[set(c[k]) for k in ("development","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
if __name__=="__main__":unittest.main()
