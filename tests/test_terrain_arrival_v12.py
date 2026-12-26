# SPDX-License-Identifier: Apache-2.0
import gzip,hashlib,json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_arrival_v12 import SEEDS,digest,student_model,LO,HI

def general():
    p=ROOT/"evidence/terrain_arrival_v12";i=json.loads((p/"index.json").read_text());r={}
    for k in i["order"]:
        if k in i["phase_files"]:
            f=i["phase_files"][k];b=gzip.decompress((p/f["file"]).read_bytes());assert hashlib.sha256(b).hexdigest()==f["sha256"]
            r[k]=json.loads(b)
        else:r[k]=i["base"][k]
    assert hashlib.sha256((json.dumps(r,indent=2)+"\n").encode()).hexdigest()==i["source_sha256"]
    return r
def read(name):
    with gzip.open(ROOT/"evidence"/name,"rt") as f:return json.load(f)
class ArrivalTests(unittest.TestCase):
    def test_exact_report_dataset_and_numeric_model(self):
        r=general();self.assertEqual(r["train"]["labels"],533);self.assertEqual(r["train"]["updates"],1500)
        with np.load(ROOT/"datasets/arrival_v12/train.npz",allow_pickle=False) as z:a={k:z[k] for k in z.files}
        self.assertEqual(a["x"].shape,(533,59));self.assertEqual(set(a["seed"]),set(SEEDS["train"]))
        for k,v in a.items():self.assertEqual(digest(v),r["train"]["hashes"][k])
        with np.load(ROOT/"models/terrain_arrival_student_v12.npz",allow_pickle=False) as z:w={k:z[k] for k in z.files}
        p=student_model(w)(a["x"][0]);self.assertTrue(np.isfinite(p).all() and np.all(p>=LO) and np.all(p<=HI))
        self.assertFalse(r["isolated_candidates_passed"]["teacher"]);self.assertFalse(r["isolated_candidates_passed"]["student"])
    def test_restricted_qualification(self):
        r=read("terrain_arrival_medium_v12.json.gz")
        groups=[set(s) for s in SEEDS.values()]+[set(s) for s in r["seeds"].values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        self.assertTrue(r["restricted_candidates_passed"]["teacher"]);self.assertFalse(r["restricted_candidates_passed"]["student"])
        self.assertEqual(r["test"]["teacher"]["summary"]["success"],18)
        self.assertEqual(r["test"]["baseline"]["summary"]["success"],11)
        self.assertEqual(r["test"]["teacher"]["summary"]["falls"],0)
        self.assertEqual(r["test"]["teacher"]["summary"]["exits"],0)
        for group in ("validation","test"):
            for arm in r[group].values():
                self.assertTrue(all(.345<=x["distance_m"]<=.395 for x in arm["trials"]))
        self.assertFalse(r["route_promotion"])
    def test_gap_isolation_and_replay(self):
        r=read("terrain_gap_probe_v12.json.gz")
        self.assertEqual(r["summary"]["all"]["success"],5);self.assertEqual(len(r["trials"]),16)
        self.assertTrue(all(x["obstacle"]==0 and x["peak_obstacle_force_N"]<=1 and x["peak_body_edge_m"]<=.8 for x in r["trials"] if x["success"]))
        d=json.loads((ROOT/"assets/terrain_gap_v12_demo.json").read_text())
        a=next(x for x in r["trials"] if (x["seed"],x["obstacle"],x["side"])==(d["seed"],d["obstacle"],d["side"]))
        self.assertTrue(d["exact_receipt"] and a["success"]);self.assertEqual(a["native_substeps"],d["native_substeps"])

if __name__=="__main__":unittest.main()
