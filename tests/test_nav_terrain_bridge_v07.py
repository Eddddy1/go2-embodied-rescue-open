# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT
from training_public.nav_terrain_bridge_v07 import C,layout,make_model
class NavTerrainBridgeTests(unittest.TestCase):
    def test_layout_seed_contract(self):
        self.assertEqual(len(C["layout_seeds"]),len(set(C["layout_seeds"])))
        self.assertEqual(set(s%4 for s in C["layout_seeds"]),set(range(4)))
        a,b,c=layout(C["layout_seeds"][1]);x,y,z=layout(C["layout_seeds"][1])
        for i,j in zip((a,b,c),(x,y,z)):np.testing.assert_array_equal(i,j)
        self.assertEqual(c.shape,(3,6));self.assertTrue((c[:,4]>0).all())
    def test_scene_groups_and_digest(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        a,g,h,boxes,strips=make_model(cache,C["layout_seeds"][1])
        _,g2,h2,_,_=make_model(cache,C["layout_seeds"][1])
        self.assertEqual(h,h2);np.testing.assert_array_equal(g,g2)
        for name,group in (("floor",5),("terrain_0",5),("obstacle_0",0)):
            gid=mujoco.mj_name2id(a,mujoco.mjtObj.mjOBJ_GEOM,name);self.assertGreaterEqual(gid,0);self.assertEqual(int(a.geom_group[gid]),group)
