# SPDX-License-Identifier: Apache-2.0
import json,unittest
from benchmark.fetch_assets import ROOT
class NoPushReceipt(unittest.TestCase):
    def test_matched_no_push(self):
        r=json.loads((ROOT/"evidence/terrain_obstacle_nopush_v10.json").read_text())
        a,b=[r["arms"][k]["trials"] for k in ("v09_known_map","v10_known_map")]
        self.assertEqual(len(a),6)
        self.assertEqual([(x["terrain"],x["seed"]) for x in a],[(x["terrain"],x["seed"]) for x in b])
        self.assertTrue(all(x["push_control_updates"]==0 for x in a+b))
        self.assertFalse(r["gate"])
if __name__=="__main__":unittest.main()
