# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from training_public.terrain_obstacle_route_v10 import blocked_map,route,bounded_velocity,YS,near,v9
class FootprintTest(unittest.TestCase):
    def test_original_geometry_feasible_proxy(self):
        a=blocked_map(.35,.25,.525,boxes=v9.BOXES)
        p=route(np.array([.6,0]),np.array([2.,0]),a)
        self.assertTrue(len(p)>1)
        self.assertTrue(all(abs(x[1])<=.525+1e-8 and not a[near(x)] for x in p))
    def test_blocked_geometry_not_snapped(self):
        a=blocked_map(.35,.6,.175,boxes=v9.BOXES)
        self.assertFalse(route(np.array([.6,0]),np.array([2.,0]),a))
    def test_boundary_velocity(self):
        v=bounded_velocity(np.array([1.,.53]),np.array([1.4,.7]),np.array([0.,.2]),.525,.5)
        self.assertLess(v[1],0)
if __name__=="__main__":unittest.main()
