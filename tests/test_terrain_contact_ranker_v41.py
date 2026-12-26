# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma,hashlib,os
from pathlib import Path
import numpy as np,torch
from training_public import terrain_contact_ranker_v41 as v
from replay_contract import assert_native_replay
ROOT=v.ROOT/"evidence/contact_ranker_v41"
def report(path,name):
    p=path/name
    if p.exists():return json.loads(lzma.decompress(p.read_bytes()))
    idx=json.loads((path/f"{name}.index.json").read_text());pieces=[]
    for f in idx["parts"]:
        b=(path/f["file"]).read_bytes();assert v.b.sha(b)==f["sha256"];pieces.append(b)
    raw=b"".join(pieces);assert v.b.sha(raw)==idx["sha256"];return json.loads(lzma.decompress(raw))
def receipt(q):
    return dict(trace_sha256=hashlib.sha256(b"".join(q[k].tobytes() for k in ("state","elapsed","normal_N","edge_m","torque_saturation"))).hexdigest(),status=q["status"],substeps=int(q["elapsed"].sum()),x=float(q["state"][-1,0]),y=float(q["state"][-1,1]),edge=float(max(q["edge_m"])),peak=float(max(q["normal_N"])))
class ContactRanker(unittest.TestCase):
    def test_split_families(self):
        sets=[set(n for z in q.values() for n in z) for q in v.SEEDS.values()]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertNotIn("combined",v.SEEDS["train"]);self.assertIn("combined",v.SEEDS["test"])
        self.assertEqual(v.H,12)
    def test_archive_features_and_results(self):
        s=json.loads((ROOT/"summary.json").read_text())
        for split in v.SEEDS:
            courses=report(ROOT/split,"courses.json.xz");g=v.b.unpack(ROOT/split);r=s["split"][split];self.assertEqual(len(g),r["native"]["groups"])
            self.assertEqual(len(courses),2*sum(map(len,v.SEEDS[split].values())));self.assertEqual(sum(x["branch_groups"] for x in courses),len(g))
            for z in g:
                req,a=v.b.plans(z["previous"],z["lo"],z["hi"]);np.testing.assert_array_equal(a,z["action"]);np.testing.assert_array_equal(req,z["requested"])
                h,a=v.inputs(z);self.assertEqual(h.shape,(9,12,len(v.IDX)+15));self.assertEqual(a.shape,(9,12,12))
                # Simulator-only domain/setup parameters and actual future
                # outcomes are excluded from model inputs.
                old=h.copy();z["condition"]*=2
                np.testing.assert_array_equal(v.inputs(z)[0],old)
                y,u,c,cm,t,rm=v.targets(z);self.assertEqual(cm.shape,(9,20));self.assertTrue(np.isfinite(t).all())
                for i,q in enumerate(z["branches"]):
                    np.testing.assert_array_equal(q["state"][0],z["branches"][0]["state"][0]);self.assertLessEqual(sum(q["elapsed"]),120)
                    if len(q["elapsed"])<12:self.assertEqual(cm[i,12:].sum(),0.)
                    if len(q["elapsed"])<8:self.assertEqual(cm[i,4:12].sum(),0.)
            rows=report(ROOT/split,"ranks.json.xz")
            for k,q in rows.items():self.assertEqual(v.b.summarize(q),r["ranking"][k])
            for k in ("v31","action","direct","fixed"):self.assertEqual(v.intervals(rows["contact"],rows[k]),r["paired_layout_mixed_ci"][k])
        for name in ("contact","direct"):
            p=v.ROOT/f"models/terrain_contact_ranker_{name}_v41.npz";self.assertEqual(v.b.sha(p.read_bytes()),s["fit"][name]["weight_sha256"]);model=v.load_model(p)
            h,a=v.inputs(g[0]);z,c,r=model(torch.tensor(h),torch.tensor(a));self.assertEqual(tuple(c.shape),(9,20));self.assertTrue(torch.isfinite(z).all())
        self.assertFalse(s["online_promotion"])
    def test_native_mixed_replay(self):
        groups=v.b.unpack(ROOT/"test");g=next(q for q in groups if any(v.b.labels(q)[0]) and not all(v.b.labels(q)[0]))
        cache=v.ensure_assets(Path(os.environ.get("GO2_ASSET_CACHE",str(v.ROOT/".asset_cache"))));ref=v.fetch_reference(cache/"rough_reference_v04");e,_=v.b.v27.make_course(cache,ref,g["seed"],g["domain"]);safe=v.b.labels(g)[0]
        for i in (int(np.where(safe)[0][0]),int(np.where(~safe)[0][0])):
            args=(e,g,g["requested"][i],g["action"][i]);a=receipt(v.b.p.branch(*args));b=receipt(v.b.p.branch(*args));r=receipt(g["branches"][i]);assert_native_replay(self,a,b,r,("status","substeps"),{"x":.001,"y":.001,"edge":.001,"peak":1.})
if __name__=="__main__":unittest.main()
