# SPDX-License-Identifier: Apache-2.0
"""Corrected active view: causal station evidence, sampled turn gate, native outputs."""
import hashlib,json,math,unittest
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_active_verify_v183 import ACTIVE_CONF,candidate_point
from training_public.rescue_active_align_v183 import ALIGN_CONF
from training_public.rescue_mission_v183 import DEV,TEST,summary
from training_public.rescue_marker_contract import sha
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"evidence/rescue_mission_align_v183";REF=ROOT/"evidence/rescue_mission_v183"
class AlignViewV183(unittest.TestCase):
    def test_lock(self):
        q=json.loads((DATA/"lock.json").read_text());self.assertEqual(q["config"],ACTIVE_CONF);self.assertEqual(q["align"],ALIGN_CONF)
        self.assertEqual(q["development"],list(DEV));self.assertEqual(q["test"],list(TEST))
        self.assertEqual(q["base_protocol_sha"],hashlib.sha256((REF/"protocol_lock.json").read_bytes()).hexdigest())
        self.assertEqual(q["failed_candidate_lock_sha"],hashlib.sha256((ROOT/"evidence/rescue_mission_active_v183/lock.json").read_bytes()).hexdigest())
        for p,h in q["source_sha"].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)
    def test_development(self):self.check("development",DEV)
    def check(self,split,seeds):
        rows=read(DATA/f"{split}_rows.json.gz");self.assertEqual({r["seed"] for r in rows},set(seeds))
        for r in rows:
            self.assertEqual(r["reset_count"],1);self.assertLessEqual(r["rgb_renders"],18);self.assertLessEqual(r["duration_s"],65.)
            for d in r["active_decisions"]:
                self.assertEqual(d["source_station"],d["station"]);self.assertGreaterEqual(d["current_cycle_views"],3)
                self.assertLessEqual(d["capture_count"],15)
                b=np.unpackbits(np.frombuffer(bytes.fromhex(d["blocked_hex"]),dtype=np.uint8))[:math.prod(d["shape"])].reshape(d["shape"]).astype(bool)
                g,choices=candidate_point(np.asarray(d["evidence"]),b,np.asarray(d["scan"]),np.asarray(d["estimated_xy"]),d["estimated_yaw"],d["report_xy"])
                if g is None:self.assertIsNone(d["selected"])
                else:np.testing.assert_allclose(g,d["selected"],atol=1e-9)
            for e in r["transitions"]:
                x=e["event"]
                if x["kind"]=="verify_turn":
                    self.assertGreaterEqual(x["nearest_m"],.60);self.assertEqual(x["cmd"][:2],[0.,0.]);self.assertEqual(abs(x["cmd"][2]),.8)
            p=DATA/r["archive"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r["archive_sha256"])
            with np.load(p,allow_pickle=False) as z:
                for f,img,mask in zip(r["frames"],z["rgb"],z["mask"]):self.assertEqual(sha(img),f["rgb_sha"]);self.assertEqual(sha(mask),f["mask_sha"])
        q=summary([r for r in read(REF/f"{split}_rows.json.gz") if r["mode"]=="fixed"]+rows);a=json.loads((DATA/f"{split}_summary.json").read_text())
        for k in ("strict_gain","strict_loss","correct_gain","correct_loss","new_unsafe"):self.assertEqual(q[k],a[k])
if __name__=="__main__":unittest.main()
