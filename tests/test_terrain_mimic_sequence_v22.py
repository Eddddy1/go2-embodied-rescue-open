# SPDX-License-Identifier: Apache-2.0
import hashlib,json,lzma,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_mimic_sequence_v22 as v
class MimicSequenceTests(unittest.TestCase):
    def test_projection_and_split(self):
        train={x for seeds in v.C["train"].values() for x in seeds};test={x for seeds in v.C["test"].values() for x in seeds}
        self.assertFalse(train&test)
        tri=np.array([[0.,-.18],[.20,.18],[-.20,.18]])
        p=v.project_com(tri,np.array([0.,.17]),np.array([0.,0.]),[-.05,.05],.105)
        self.assertIsNotNone(p);self.assertLessEqual(abs(p[1]),.05);self.assertLessEqual(np.linalg.norm(p),.105)
        self.assertIsNone(v.project_com(tri,np.array([0.,.17]),np.array([0.,0.]),[.5,.6],.105))
    def test_native_reference_chain(self):
        root=ROOT/"evidence/mimic_sequence_v22/reference";idx=json.loads((root/"index.json").read_text())
        n=0;previous={}
        for q in idx["episodes"]:
            for f in q["files"]:
                p=root/f["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),f["sha256"]);self.assertLess(p.stat().st_size,900000)
                with np.load(p,allow_pickle=False) as z:
                    a=z["state_chain"];self.assertEqual(len(a),len(z["target"])+1);self.assertEqual(z["target"].shape[1],12)
                    self.assertTrue(np.isfinite(a).all() and np.isfinite(z["target"]).all())
                    key=(q["scene"],q["seed"])
                    if key in previous:np.testing.assert_array_equal(previous[key],a[0])
                    previous[key]=a[-1].copy();n+=len(a)-1
        self.assertEqual(n,idx["controls"])
    def test_native_same_runner_replay(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        rep=json.loads(lzma.decompress((ROOT/"evidence/mimic_sequence_v22/test_flat.json.xz").read_bytes()))
        old=next(r for r in rep["trials"] if r["arm"]=="projected" and r["success_6"])
        self.assertEqual(v.digest(np.asarray(old["onset_state"],np.float64)),old["onset_sha256"])
        a,_=v.sequence(cache,old["seed"],old["scene"],old["arm"]);b,_=v.sequence(cache,old["seed"],old["scene"],old["arm"])
        assert_native_replay(self,a,b,old,discrete=("readiness","complete_steps","risk","stop","success_4","success_6","native_substeps"),numeric={"progress_m":.001,"min_corridor_margin_m":.001,"peak_normal_N":1.,"peak_nonfoot_N":1.})
if __name__=="__main__":unittest.main()
