# SPDX-License-Identifier: Apache-2.0
import json,gzip,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_disturbance_onset_v14 as m
class DisturbanceOnsetTests(unittest.TestCase):
    def test_groups_and_numeric(self):
        g=[set(m.C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*g)),sum(map(len,g)))
        net=m.load(ROOT/"models/terrain_disturbance_onset_v14.npz")
        self.assertEqual(tuple(net(m.torch.zeros(1,m.DIM)).shape),(1,len(m.A)))
        with np.load(ROOT/"evidence/terrain_disturbance_onset_labels_v14.npz",allow_pickle=False) as z:
            self.assertEqual(z["observations"].shape[1],m.DIM);self.assertEqual(len(z["observations"]),len(z["actions"]))
    def test_same_impulse_and_replay(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        m.b.init(cache,[])
        items,_=m.read(ROOT/"evidence/disturbance_onset_v14_data/test")
        report=json.loads(gzip.decompress((ROOT/"evidence/terrain_disturbance_onset_test_v14.json.gz").read_bytes()))
        i=next(i for i,r in enumerate(report["arms"]["learned"]["trials"]) if r["eligible"])
        item=items[i];net=m.load(ROOT/"models/terrain_disturbance_onset_v14.npz")
        for n,a in (("delayed",0),("immediate",1),("learned",0)):
            q,_=m.run(item,a,net if n=="learned" else None);old=report["arms"][n]["trials"][i]
            repeat,_=m.run(item,a,net if n=="learned" else None)
            assert_native_replay(self,q,repeat,old,
                ("action","steps","physics_steps","push_physics_steps","full_impulse","numerical_valid","warnings","feet","stable","terminal_success","peak_success","detected_s","fall_s","active_s","response_before_fall","first_upright_after_fall_s"),
                {"displacement_m":.001,"max_displacement_m":.001,"upright":.001,"height_m":.001,
                 "speed_mps":.001,"angular_rad_s":.01,"force_peak_N":1.,"foot_force_peak_N":1.,"foot_normal_impulse_Ns":.1,
                 "applied_impulse_Ns":1e-9,"applied_roll_impulse_Nms":1e-9,"final_stable_s":1e-9})
            self.assertTrue(q["full_impulse"]);self.assertTrue(q["numerical_valid"])
            self.assertAlmostEqual(q["applied_impulse_Ns"],item[0]["direction"]*item[0]["force_N"]*item[0]["planned_force_controls"]*.02)
    def test_prior_force_artifact_replay(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        a=m.audit(cache);self.assertTrue(a["passive_exact_settled_replay"])
        self.assertGreater(a["peak"]["foot_normal_N"],m.C["contact_force_cap_N"])
        self.assertEqual(a["peak"]["warning_counts"],[0]*len(a["peak"]["warning_counts"]))
if __name__=="__main__":unittest.main()
