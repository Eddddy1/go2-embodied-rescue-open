# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_trigger_support_v13 as m
class TriggerSupportTests(unittest.TestCase):
    def test_groups_and_model(self):
        groups=[set(m.C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        net=m.load(ROOT/"models/terrain_trigger_support_v13.npz")
        self.assertEqual(tuple(net(m.torch.zeros(1,m.DIM)).shape),(1,len(m.A)))
        with np.load(ROOT/"evidence/terrain_trigger_support_labels_v13.npz",allow_pickle=False) as z:
            self.assertEqual(z["observations"].shape[1],m.DIM)
            self.assertEqual(len(z["actions"]),len(z["observations"]))
    def test_native_trigger_replay(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        rows,_=m.rows(ROOT/"evidence/dynamic_fall_v13_support_data/v13_test")
        m.b.init(cache,[])
        row,t,s=next(x for x in rows if x[0]["status"]=="DYNAMIC_FALL")
        report=json.loads(gzip.decompress((ROOT/"evidence/terrain_trigger_support_test_v13.json.gz").read_bytes()))
        q=m.rollout(m.b.MODELS[row["terrain"]],t,s,0)
        reference=next(x for x in report["arms"]["delayed_passive"]["trials"] if x["seed"]==row["seed"] and x["direction"]==row["direction"])
        self.assertEqual(q["trace_sha256"],reference["trace_sha256"])
        self.assertEqual(q["early_state_sha256"],row["state_sha256"])
        self.assertEqual(q["early_active_substeps"],0)
        model=m.load(ROOT/"models/terrain_trigger_support_v13.npz")
        rig=m.Rig(m.b.MODELS[row["terrain"]]);rig.restore(t)
        before=rig.capture();x=m.feature(rig);np.testing.assert_array_equal(before,rig.capture())
        with m.torch.no_grad():a=int(model(m.torch.from_numpy(x)[None]).argmax())
        candidate=m.rollout(rig.m,t,s,a)
        expected=next(x for x in report["arms"]["learned"]["trials"] if x["seed"]==row["seed"] and x["direction"]==row["direction"])
        self.assertEqual(candidate["trace_sha256"],expected["trace_sha256"])
        self.assertEqual(candidate["early_active_substeps"],70 if a else 0)
if __name__=="__main__":unittest.main()
