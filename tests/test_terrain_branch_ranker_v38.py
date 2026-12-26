# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest,hashlib
import numpy as np
from training_public import terrain_branch_ranker_v38 as v
from replay_contract import assert_native_replay
ROOT=v.ROOT/"evidence/branch_ranker_v38"
def report(path,name):
    p=path/name
    if p.exists():return json.loads(lzma.decompress(p.read_bytes()))
    idx=json.loads((path/f"{name}.index.json").read_text());parts=[]
    for f in idx["parts"]:
        b=(path/f["file"]).read_bytes();assert v.sha(b)==f["sha256"];parts.append(b)
    b=b"".join(parts);assert v.sha(b)==idx["sha256"];return json.loads(lzma.decompress(b))
def receipt(q):
    a=[q[k].tobytes() for k in ("state","elapsed","normal_N","edge_m","torque_saturation")]
    return dict(trace_sha256=hashlib.sha256(b"".join(a)).hexdigest(),status=q["status"],substeps=int(q["elapsed"].sum()),x=float(q["state"][-1,0]),y=float(q["state"][-1,1]),edge=float(max(q["edge_m"])),peak=float(max(q["normal_N"])))
class BranchRanker(unittest.TestCase):
    def test_seeds_and_plans(self):
        sets=[set(n for z in q.values() for n in z) for q in v.SEEDS.values()]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        prev=np.zeros((v.H,12));prev[-1]=.03
        req,a=v.plans(prev,np.full(12,-.3),np.full(12,.09));self.assertEqual(req.shape,(v.NPLAN,v.H,12));np.testing.assert_array_equal(a,np.clip(req,-.3,.09))
    def test_archive_models_and_rankings(self):
        s=json.loads((ROOT/"summary.json").read_text())
        for split in v.SEEDS:
            courses=report(ROOT/split,"courses.json.xz");g=v.unpack(ROOT/split);r=s["split"][split];self.assertEqual(len(g),r["native"]["groups"])
            self.assertEqual(len(courses),2*sum(map(len,v.SEEDS[split].values())))
            self.assertEqual(sum(q["branch_groups"] for q in courses),len(g))
            for z in g:
                req,a=v.plans(z["previous"],z["lo"],z["hi"]);np.testing.assert_array_equal(a,z["action"]);np.testing.assert_array_equal(req,z["requested"])
                self.assertEqual(z["prior_states"].shape,(v.H,2,63));self.assertEqual(z["prior_commands"].shape,(v.H,3))
                safe,_,_=v.labels(z)
                for i,q in enumerate(z["branches"]):
                    np.testing.assert_array_equal(q["state"][0],z["branches"][0]["state"][0]);self.assertLessEqual(sum(q["elapsed"]),v.H*10)
                    self.assertEqual(safe[i],q["status"]=="RUNNING" and len(q["elapsed"])==v.H and np.all(q["elapsed"]==10))
                # No friction/mass/height scale or geom condition is an input.
                prev=v.features(z);z["condition"]*=2;np.testing.assert_array_equal(v.features(z),prev)
            ranks=report(ROOT/split,"ranks.json.xz")
            for k,q in ranks.items():self.assertEqual(v.summarize(q),r["ranking"][k])
        for name in ("action","state"):
            f=v.ROOT/f"models/terrain_branch_ranker_{name}_v38.npz";self.assertEqual(v.sha(f.read_bytes()),s["fit"][name]["weight_sha256"]);v.load_model(f)
        self.assertFalse(s["online_promotion"])
    def test_native_same_runner_and_archive(self):
        groups=v.unpack(ROOT/"test")
        # First mixed group in deterministic archive order: one safe and one
        # unsafe branch, both cloned from the exact common integration state.
        g=next(q for q in groups if any(v.labels(q)[0]) and not all(v.labels(q)[0]));cache=v.ensure_assets(v.ROOT/".asset_cache");ref=v.fetch_reference(cache/"rough_reference_v04")
        e,_=v.v27.make_course(cache,ref,g["seed"],g["domain"])
        safe=v.labels(g)[0]
        for i in (int(np.where(safe)[0][0]),int(np.where(~safe)[0][0])):
            args=(e,g,g["requested"][i],g["action"][i]);a=receipt(v.p.branch(*args));b=receipt(v.p.branch(*args));r=receipt(g["branches"][i]);assert_native_replay(self,a,b,r,("status","substeps"),{"x":.001,"y":.001,"edge":.001,"peak":1.})
if __name__=="__main__":unittest.main()
