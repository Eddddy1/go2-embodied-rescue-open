# SPDX-License-Identifier: Apache-2.0
import unittest,numpy as np
from training_public.nav_terrain_adapter_v07 import C,BodyTracker,gate
class NavAdapterTests(unittest.TestCase):
    def test_bounds_and_stop(self):
        a=BodyTracker(C["candidates"][1])
        for i in range(30):
            u=a(np.array([.55,.22,.8]),np.array([0,0,-4,-2,-3,0]))
            self.assertTrue((u>=np.array([0,-.4,-.8])).all());self.assertTrue((u<=np.array([.8,.4,.8])).all())
        np.testing.assert_array_equal(a(np.zeros(3),np.ones(6)),np.zeros(3))
        np.testing.assert_array_equal(a.int,np.zeros(3))
    def test_strict_family_gate(self):
        a=[{"family":f,"status":"REACHED"} for f in range(4)]
        b=[{"family":f,"status":"TIMEOUT"} for f in range(4)]
        self.assertTrue(gate(a,[b,b]));a[0]["status"]="OBSTACLE_CONTACT";self.assertFalse(gate(a,[b,b]))
