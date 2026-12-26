# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from training_public.nav_range_guard_v08 import SweptRangeGuard,C,CFG,ANG
class RangeGuardTests(unittest.TestCase):
    def test_sweep_straight_obstacle(self):
        g=SweptRangeGuard();vel=np.zeros(6)
        self.assertTrue(g.clear(np.array([[2.,0.]]),np.array([.55,0.,0.]),vel))
        self.assertFalse(g.clear(np.array([[.45,0.]]),np.array([.55,0.,0.]),vel))
        self.assertTrue(g.clear(np.empty((0,2)),np.array([.55,0.,0.]),vel))
    def test_invalid_and_goal_stop(self):
        g=SweptRangeGuard();scan=np.full(72,4.)
        a,b=g(scan,np.array([.4,0.,0.]),0.,.1,np.zeros(6))
        np.testing.assert_array_equal(a,np.zeros(3));self.assertFalse(b)
        scan[0]=np.nan;a,b=g(scan,np.array([.4,0.,0.]),0.,1.,np.zeros(6));self.assertTrue(b);np.testing.assert_array_equal(a,np.zeros(3))
