# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from training_public.terrain_primitives_v11 import CONFIG,wrap,primitive_summary
class PrimitiveTests(unittest.TestCase):
    def test_wrap(self):
        self.assertAlmostEqual(wrap(2*np.pi+.12),.12)
    def test_disjoint(self):
        c=json.loads(CONFIG.read_text());ss=[set(sum(c[k].values(),[])) for k in ("development","validation","test","route_test")]
        self.assertEqual(len(set.union(*ss)),sum(map(len,ss)))
    def test_summary(self):
        r=[{"success":True,"turn":{"status":"SUCCESS"},"straight":{"status":"SUCCESS"},"stop":{"status":"SUCCESS"}},{"success":False,"turn":{"status":"FALL"},"straight":None,"stop":None}]
        self.assertEqual(primitive_summary(r),{"n":2,"turn":1,"straight":1,"sequence":1,"fall_exit":1})
if __name__=="__main__":unittest.main()
