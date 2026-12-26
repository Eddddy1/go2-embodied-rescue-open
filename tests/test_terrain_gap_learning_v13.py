# SPDX-License-Identifier: Apache-2.0
import gzip,hashlib,json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_second_gap_v13 import SPLITS,digest,predictor,CLASSES

def read_index(name):
    p=ROOT/"evidence"/name;i=json.loads((p/"index.json").read_text());r={}
    for k in i["order"]:
        if k in i["phase_files"]:
            f=i["phase_files"][k];b=gzip.decompress((p/f["file"]).read_bytes());assert hashlib.sha256(b).hexdigest()==f["sha256"];r[k]=json.loads(b)
        else:r[k]=i["base"][k]
    assert hashlib.sha256((json.dumps(r,indent=2)+"\n").encode()).hexdigest()==i["source_sha256"];return r
class GapTests(unittest.TestCase):
    def test_second_gap_label_archive_and_nonpenetrating_init(self):
        r=read_index("terrain_second_gap_v13")
        with np.load(ROOT/"datasets/second_gap_v13/train.npz",allow_pickle=False) as z:a={k:z[k] for k in z.files}
        self.assertEqual(a["x"].shape,(480,59))
        for k,v in a.items():self.assertEqual(digest(v),r["train"]["array_hashes"][k])
        self.assertEqual(set(a["seed"]),set(SPLITS["train"]))
        self.assertEqual(r["train"]["branch_substeps"],229467)
        with np.load(ROOT/"models/terrain_second_gap_student_v13.npz",allow_pickle=False) as z:w={k:z[k] for k in z.files}
        self.assertIn(predictor(w)(a["x"][0]),range(len(CLASSES)))
        for split in ("validation","test"):
            q=r[split]
            for x,y in zip(q["corrected"]["trials"],q["student"]["trials"]):
                self.assertEqual(x["seed"],y["seed"]);self.assertEqual(x["height_correction_m"],y["height_correction_m"])
                self.assertGreaterEqual(x["corrected_min_ground_contact_m"],-.001)
                self.assertEqual(x["initial_xy"],y["initial_xy"])
            self.assertEqual(q["student"]["summary"]["all"]["success"],0)
        self.assertFalse(r["isolated_gate"])
    def test_normal_origin_crab_and_exact_video(self):
        r=read_index("terrain_crab_entry_v13");self.assertEqual(r["test"]["analytic"]["summary"]["success"],4)
        self.assertFalse(r["full_first_gap_candidate_passed"])
        d=json.loads((ROOT/"assets/terrain_crab_v13_demo.json").read_text())
        x=next(x for x in r["test"]["analytic"]["trials"] if x["seed"]==d["seed"])
        self.assertLess(abs(x["initial_xy"][0]),.08);self.assertTrue(x["success"]);self.assertTrue(d["exact_receipt"])
        self.assertEqual(x["native_substeps"],d["native_substeps"])
        self.assertEqual(x["peak_obstacle_force_N"],0)
        self.assertLessEqual(x["peak_body_edge_m"],.8)
    def test_fresh_matched_comparator_no_promotion(self):
        with gzip.open(ROOT/"evidence/terrain_crab_comparison_v13.json.gz","rt") as f:r=json.load(f)
        q=r["test"];self.assertEqual(q["v12"]["summary"]["success"],0);self.assertEqual(q["crab"]["summary"]["success"],4)
        self.assertEqual(q["crab"]["summary"]["contacts"],1);self.assertEqual(q["crab"]["summary"]["exits"],2)
        self.assertFalse(r["isolated_first_gap_gate"]);self.assertFalse(r["route_promotion"])
        first=read_index("terrain_crab_entry_v13")
        self.assertFalse(set(r["seeds"]["validation"]+r["seeds"]["test"])&set(sum(first["seeds"].values(),[])))

if __name__=="__main__":unittest.main()
