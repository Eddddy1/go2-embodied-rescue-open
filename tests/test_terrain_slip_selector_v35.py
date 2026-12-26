# SPDX-License-Identifier: Apache-2.0
import hashlib,json,lzma,unittest
from pathlib import Path
import numpy as np
from training_public import terrain_slip_selector_v35 as v
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evidence/slip_selector_v35"
class SlipSelector(unittest.TestCase):
    def test_split_and_context(self):
        groups=[set(i for a in q.values() for i in a) for q in v.SEEDS.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        c=v.context([[.1,3.,-.02,.2,.98,.04,0.,0.],[.3,2.,-.05,.3,.99,.06,.01,0.]])
        self.assertEqual(c.shape,(9,));self.assertTrue(np.isfinite(c).all());self.assertAlmostEqual(c[0],.2)
    def test_archive_and_fit(self):
        index=json.loads((OUT/"train_index.json").read_text());parts=[]
        for f in index["parts"]:
            b=(OUT/f["file"]).read_bytes();self.assertEqual(hashlib.sha256(b).hexdigest(),f["sha256"]);parts.append(b)
        b=b"".join(parts);self.assertEqual(hashlib.sha256(b).hexdigest(),index["sha256"]);r=json.loads(lzma.decompress(b))
        self.assertEqual(len(r["trials"]),sum(map(len,v.SEEDS["train"].values()))*6)
        for x in r["trials"]:
            if x["archive"]:
                self.assertEqual(x["first_status"],"SUCCESS");self.assertTrue(x["numeric_valid"])
                prev=None;total=0
                for f in x["archive"]:
                    path=OUT/"reference"/f["file"]
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),f["sha256"])
                    with np.load(path,allow_pickle=False) as z:
                        self.assertEqual(len(z["state_chain"]),f["rows"]+1)
                        if prev is not None:self.assertTrue(np.array_equal(prev,z["state_chain"][0]))
                        prev=z["state_chain"][-1];total+=int(z["substeps"].sum())
                self.assertEqual(total,x["first_substeps"])
        # Profile 0 changes no command and must reproduce frozen v32.
        by={(x["seed"],x["arm"]):x for x in r["trials"]}
        for seed in {x["seed"] for x in r["trials"]}:
            a,b=by[seed,"v32"],by[seed,"profile0"]
            self.assertEqual(a["first_trace_sha256"],b["first_trace_sha256"])
            self.assertEqual(a["status"],b["status"])
        if r["fit"]["trained"]:
            model=ROOT/"models/terrain_slip_selector_v35.npz"
            self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(),r["fit"]["model_sha256"])
            actor=v.load_actor(model);self.assertEqual(actor(np.full(9,np.inf)),0)
            self.assertEqual(actor(np.full(9,1000.)),0)
            with np.load(OUT/"labels.npz",allow_pickle=False) as z:
                self.assertEqual(len(z["profile"]),len(r["fit"]["labels"]))
                self.assertTrue(all(0<=actor(x)<=3 for x in z["context"]))
            for s in ("validation","test"):
                q=json.load(lzma.open(OUT/f"{s}.json.xz"));self.assertEqual(len(q["trials"]),sum(map(len,v.SEEDS[s].values()))*3)
                self.assertEqual({x["seed"] for x in q["trials"]},set(i for a in v.SEEDS[s].values() for i in a))
if __name__=="__main__":unittest.main()
