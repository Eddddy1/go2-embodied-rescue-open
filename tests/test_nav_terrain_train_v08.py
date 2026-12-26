# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from training_public.nav_terrain_train_v08 import C,launch,gate,metrics
class NavTerrainTrainingTests(unittest.TestCase):
    def test_split_and_launch(self):
        sets=[set(C[k+"_layouts"]) for k in ("train","validation","aggregation","test")]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertEqual(launch(8601,"nominal"),([0.,0.],0.))
        self.assertEqual(launch(8601,"off_center_yaw"),launch(8601,"off_center_yaw"))
        p,y=launch(8601,"off_center_yaw");self.assertTrue(.12<=p[0]<=.30 and .25<=abs(p[1])<=.48 and .65<=abs(y)<=1.25)
    def test_family_gate(self):
        b=[{"family":f,"launch":"nominal","status":"TIMEOUT"} for f in range(4)]
        a=[{"family":f,"launch":"nominal","status":"REACHED"} for f in range(4)]
        self.assertTrue(gate(a,b));a[0]["status"]="FALL";self.assertFalse(gate(a,b))
        self.assertEqual(metrics(b)["all"]["TIMEOUT"],4)
