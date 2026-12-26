# SPDX-License-Identifier: Apache-2.0
import unittest,json,gzip
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_learned_contact_brake_v12 as m
class LongBrakeTests(unittest.TestCase):
    def test_label_and_weight_receipts(self):
        report=json.loads(gzip.decompress((ROOT/"evidence/terrain_learned_contact_long_v12_training.json.gz").read_bytes()))
        self.assertEqual(report["config"]["lookahead"],12)
        self.assertTrue(set(report["config"]["validation"]+report["config"]["test"]).isdisjoint(m.C["validation"]+m.C["test"]))
        with np.load(ROOT/"evidence/terrain_learned_contact_long_labels_v12.npz",allow_pickle=False) as z:
            self.assertEqual(z["bc_obs"].shape,(234,57));self.assertEqual(z["dagger_obs"].shape,(45,57))
            for prefix,rec in (("bc",report["bc_receipt"]),("dagger",report["dagger_receipt"])):
                for key,hashkey in (("obs","observations_sha256"),("action","actions_sha256"),("costs","costs_sha256")):
                    self.assertEqual(m.d7.digest(z[prefix+"_"+key]),rec[hashkey])
        model=m.load(ROOT/"models/terrain_learned_contact_long_v12.npz")
        self.assertIn(m.decide(model,np.zeros(57,np.float32)),range(7))
if __name__=="__main__":unittest.main()
