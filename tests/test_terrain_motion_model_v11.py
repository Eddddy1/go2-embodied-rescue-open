# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_motion_model_v11 import RESPONSE,PRIM,digest,errors,gate,load_model,summarize

def read(name):
    with gzip.open(ROOT/"evidence"/name,"rt") as f:return json.load(f)
class MotionModelTests(unittest.TestCase):
    def test_data_and_model(self):
        r=read("terrain_motion_model_v11.json.gz")
        with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k] for k in z.files}
        predictor=load_model(w)
        groups=[set(x) for x in RESPONSE.values()]+[set(x) for x in PRIM.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for s,n in (("train",560),("validation",224),("test",280)):
            with np.load(ROOT/"datasets/motion_model_v11"/(s+".npz"),allow_pickle=False) as z:a={k:z[k] for k in z.files}
            self.assertEqual(len(a["x"]),n);self.assertEqual(a["x"].shape[1],55)
            for k,b in a.items():self.assertEqual(digest(b),r["response"][s]["hashes"][k])
            self.assertAlmostEqual(errors(predictor(a["x"]),a)["mean_planar_endpoint_m"],r["response"][s]["learned"]["mean_planar_endpoint_m"],places=6)
        self.assertLess(r["response"]["test"]["learned"]["mean_planar_endpoint_m"],r["response"]["test"]["kinematic"]["mean_planar_endpoint_m"])
        self.assertTrue(r["validation_gate"]);self.assertFalse(r["test_gate"]);self.assertFalse(r["promotion"])
    def test_turn_only_gate(self):
        r=read("terrain_motion_turn_only_v11.json.gz")
        self.assertTrue(r["isolated_turn_gate"])
        for split,q in r["primitives"].items():
            a=q["baseline"];b=q["turn_only"]
            self.assertEqual(a["summary"],summarize(a["trials"]))
            self.assertEqual(b["summary"],summarize(b["trials"]))
            self.assertTrue(gate(b["summary"],a["summary"]))
            for x,y in zip(a["trials"],b["trials"]):
                self.assertEqual(x["seed"],y["seed"])
                if x["task"]!="turn":self.assertEqual(x["trace_sha256"],y["trace_sha256"])
        self.assertEqual(r["primitives"]["test"]["turn_only"]["summary"]["all"]["success"],23)
    def test_sequence_and_route_not_promoted(self):
        r=read("terrain_turn_route_v11.json.gz")
        self.assertTrue(r["sequence_gate"]);self.assertFalse(r["promotion"])
        self.assertEqual(r["sequence"]["baseline"]["summary"]["success"],6)
        self.assertEqual(r["sequence"]["turn_only"]["summary"]["success"],12)
        self.assertTrue(all(x["summary"]["success"]==0 for x in r["route"].values()))
        self.assertEqual(r["route"]["turn_only"]["summary"]["contacts"],1)
        for arm in r["route"].values():
            for row in arm["trials"]:
                if row["status"]=="CONTACT":self.assertGreater(row["obstacle_peak_force_N"],1.)

if __name__=="__main__":unittest.main()
