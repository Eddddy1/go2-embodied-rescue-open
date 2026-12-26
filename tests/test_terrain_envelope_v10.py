# SPDX-License-Identifier: Apache-2.0
import json
import unittest
import numpy as np
import torch
from benchmark.fetch_assets import ROOT
from training_public.terrain_envelope_v10 import Net, SPLITS, digest, calibrate, metrics

class EnvelopeTests(unittest.TestCase):
    def test_splits_hashes_and_archive(self):
        groups=[set(v) for v in SPLITS.values()]+[set(range(10600,10624)),set(range(10700,10724))]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        root=ROOT/"datasets/envelope_v10"
        report=json.loads((ROOT/"evidence/terrain_envelope_v10.json").read_text())
        for s in SPLITS:
            with np.load(root/(s+".npz"),allow_pickle=False) as z:
                self.assertEqual(set(z["seed"].tolist()),set(SPLITS[s]))
                self.assertEqual(z["x"].shape[1],58)
                self.assertTrue((z["actual"]>=z["static"]-1e-10).all())
                for k in z.files:self.assertEqual(digest(z[k]),report["array_hashes"][s][k])
        for s in ("stress","screen"):
            r=json.loads((ROOT/("evidence/terrain_envelope_v10_"+s+".json")).read_text())
            with np.load(root/(s+".npz"),allow_pickle=False) as z:
                for k in z.files:self.assertEqual(digest(z[k]),r["array_hashes"][k])
    def test_frozen_model_metrics(self):
        root=ROOT/"datasets/envelope_v10"
        r=json.loads((ROOT/"evidence/terrain_envelope_v10.json").read_text())
        with np.load(ROOT/"models/terrain_envelope_v10.npz",allow_pickle=False) as z:
            mu=z["mu"];sd=z["sd"];net=Net(len(mu));net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in net.state_dict()})
            margin=float(z["calibration_m"])
        torch.set_num_threads(1);net.eval()
        for s in ("validation","test"):
            with np.load(root/(s+".npz"),allow_pickle=False) as z:a={k:z[k] for k in z.files}
            with torch.no_grad():pred=np.maximum(0.,net(torch.from_numpy(((a["x"]-mu)/sd).astype(np.float32))).numpy())
            if s=="validation":self.assertAlmostEqual(calibrate(pred,a["actual"],a["seed"]),margin,places=6)
            m=metrics(pred,a,margin)
            target=r["metrics"][s]["learned"]["calibrated"]
            for k in ("unsafe_queries","unsafe_admitted","safe_admitted","covered_episodes"):self.assertEqual(m[k],target[k])
        self.assertEqual(r["metrics"]["test"]["learned"]["calibrated"]["safe_admitted"],2477)
        self.assertEqual(r["metrics"]["test"]["learned"]["calibrated"]["unsafe_admitted"],0)
    def test_shift_gate_does_not_pass(self):
        first=json.loads((ROOT/"evidence/terrain_envelope_v10_stress.json").read_text())
        second=json.loads((ROOT/"evidence/terrain_envelope_v10_screen.json").read_text())
        self.assertGreater(first["metrics"]["learned"]["calibrated"]["unsafe_admitted"],0)
        self.assertEqual(second["domain_screening"]["unsafe_admitted"],1)

if __name__=="__main__":unittest.main()
