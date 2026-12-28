# SPDX-License-Identifier: Apache-2.0
"""Active-view archived decision proof, budget and actual evidence checks."""
import hashlib,json,math,unittest
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_active_verify_v183 import ACTIVE_CONF,candidate_point
from training_public.rescue_task_v182 import CONF,verified_pair
from training_public.rescue_mission_v183 import DEV,TEST,summary
from training_public.rescue_marker_contract import sha
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"evidence/rescue_mission_active_v183"
REF=ROOT/"evidence/rescue_mission_v183"
class ActiveViewV183(unittest.TestCase):
    def test_lock_and_published_policy(self):
        q=json.loads((DATA/"lock.json").read_text());self.assertEqual(q["config"],ACTIVE_CONF)
        self.assertEqual(q["development"],list(DEV));self.assertEqual(q["test"],list(TEST))
        self.assertEqual(hashlib.sha256((REF/"protocol_lock.json").read_bytes()).hexdigest(),q["base_protocol_sha"])
        for p,h in q["source_sha"].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)
    def test_development(self):self.check("development",DEV)
    def check(self,split,seeds):
        rows=read(DATA/f"{split}_rows.json.gz");original=read(REF/f"{split}_rows.json.gz")
        self.assertEqual({r["seed"] for r in rows},set(seeds));self.assertEqual(len(rows),len(seeds))
        for r in rows:
            self.assertEqual(r["reset_count"],1);self.assertEqual(r["native_steps"],r["controls_20ms"]*10)
            self.assertLessEqual(r["duration_s"],CONF["total_s"]+1e-9);self.assertLessEqual(r["rgb_renders"],ACTIVE_CONF["max_observations"])
            self.assertEqual(len({x["tick"] for x in r["frames"]}),len(r["frames"]))
            self.assertLessEqual(len(r["active_decisions"]),ACTIVE_CONF["max_extra_waypoints"])
            for d in r["active_decisions"]:
                self.assertLess(d["source_tick"],d["tick"]+1);self.assertLessEqual(d["capture_count"],15)
                b=np.unpackbits(np.frombuffer(bytes.fromhex(d["blocked_hex"]),dtype=np.uint8))[:math.prod(d["shape"])].reshape(d["shape"]).astype(bool)
                g,choices=candidate_point(np.asarray(d["evidence"]),b,np.asarray(d["scan"]),np.asarray(d["estimated_xy"]),d["estimated_yaw"],d["report_xy"])
                if g is None:self.assertIsNone(d["selected"])
                else:np.testing.assert_allclose(g,d["selected"],atol=1e-9)
                self.assertEqual([x["eligible"] for x in choices],[x["eligible"] for x in d["choices"]])
                self.assertTrue(any(f["rgb_sha"]==d["source_image_sha"] and f["report"] is not None and f["tick"]<=d["tick"] for f in r["frames"]))
            p=DATA/r["archive"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r["archive_sha256"])
            with np.load(p,allow_pickle=False) as z:
                self.assertEqual(len(z["rgb"]),len(r["frames"]));self.assertEqual(len(z["mask"]),len(r["frames"]))
                for f,img,mask in zip(r["frames"],z["rgb"],z["mask"]):
                    self.assertEqual(sha(img),f["rgb_sha"]);self.assertEqual(sha(mask),f["mask_sha"])
                for e in r["transitions"]:
                    np.testing.assert_allclose(z["roots"][e["tick"]*5,1:3],e["actual_xy"],atol=1e-10)
            if r["report"]:self.assertTrue(verified_pair(*r["report"]["evidence"]))
        q=summary([r for r in original if r["mode"]=="fixed"]+rows);a=json.loads((DATA/f"{split}_summary.json").read_text())
        for k in ("strict_gain","strict_loss","correct_gain","correct_loss","new_unsafe"):self.assertEqual(q[k],a[k])
if __name__=="__main__":unittest.main()
