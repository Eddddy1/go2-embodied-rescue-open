# SPDX-License-Identifier: Apache-2.0
import hashlib,json,lzma,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_success_selector_v32 as m
class SuccessSelectorTests(unittest.TestCase):
    def test_reference_chain_and_labels(self):
        root=ROOT/"evidence/success_selector_v32";idx=json.loads((root/"reference/index.json").read_text());n=0
        for e in idx["episodes"]:
            previous=None
            for f in e["files"]:
                p=root/"reference"/f.get("canonical_file",f["file"]);self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),f["sha256"]);self.assertLess(p.stat().st_size,900000)
                with np.load(p,allow_pickle=False) as z:
                    a=z["state_chain"];self.assertEqual(len(a),len(z["command"])+1);self.assertTrue(np.isfinite(a).all());self.assertEqual(z["q_target"].shape[1],12)
                    if previous is not None:np.testing.assert_array_equal(previous,a[0])
                    previous=a[-1].copy();n+=len(a)-1
            self.assertEqual(m.digest(previous),e["final_chain_sha256"])
        self.assertEqual(n,idx["controls"])
        xs=[];ys=[]
        for f in idx["label_files"]:
            p=root/f["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),f["sha256"])
            with np.load(p,allow_pickle=False) as z:xs.append(z["features"]);ys.append(z["alpha"])
        self.assertEqual(m.digest(np.concatenate(xs)),idx["features_sha256"]);self.assertEqual(m.digest(np.concatenate(ys)),idx["alpha_sha256"])
        self.assertTrue(np.all((np.concatenate(ys)>=0)&(np.concatenate(ys)<=1)))
        actor=m.load_actor(ROOT/"models/terrain_success_selector_v32.npz");self.assertIsNone(actor(np.full(m.DIM,np.nan,np.float32)))
        sets=[{s for seeds in m.C[k].values() for s in seeds} for k in ("train","validation","test")];self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
    def test_native_live_repeat(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch pinned native assets")
        r=json.loads(lzma.decompress((ROOT/"evidence/success_selector_v32/test.json.xz").read_bytes()))
        q=next((z for z in r["trials"] if z["arm"]=="learned" and z["success"] and z["numeric_valid"]),next(z for z in r["trials"] if z["arm"]=="learned"))
        t=(cache,m.fetch_reference(ref),q["seed"],q["domain"],"learned","test",ROOT/"evidence/success_selector_v32",ROOT/"models/terrain_success_selector_v32.npz")
        def receipt(z):
            z=dict(z);z["trace_sha256"]=hashlib.sha256("".join(z[k] for k in ("first_trace_sha256","second_trace_sha256","goal_trace_sha256")).encode()).hexdigest();return z
        a=receipt(m.worker(t));repeat=receipt(m.worker(t));old=receipt(q)
        assert_native_replay(self,a,repeat,old,discrete=("first_status","second_success","status","success","numeric_valid","native_substeps","goal_stable_controls"),numeric={"goal_distance":.001,"peak_body_edge_m":.001,"peak_obstacle_force_N":1.,"peak_total_normal_N":1.})
if __name__=="__main__":unittest.main()
