# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from replay_contract import assert_native_replay
from benchmark.fetch_assets import ROOT
from training_public import terrain_snag_release_v17 as m
class SnagReleaseTests(unittest.TestCase):
    def test_split_model(self):
        sets=[set(m.C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        a=m.load(ROOT/"models/terrain_snag_release_v17.npz")
        self.assertIn(a(np.zeros(m.DIM,np.float32)),range(len(m.MODES)))
        with np.load(ROOT/"evidence/terrain_snag_release_labels_v17.npz",allow_pickle=False) as z:
            self.assertEqual(z["observations"].shape[1],m.DIM);self.assertEqual(len(z["actions"]),len(z["observations"]))
    def test_native_onset_replay(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch native and rough assets")
        report=json.loads(gzip.decompress((ROOT/"evidence/terrain_snag_release_test_v17.json.gz").read_bytes()))
        row=next(r for r in report["trials"] if r["captures"] and r["captures"][0]["label_eligible"])
        c=row["captures"][0];state=np.array(c["state"],np.float64);self.assertEqual(m.digest(state),c["state_sha256"])
        sn=((state,np.array(c["reference_last"],np.float32),np.array(c["last"]),np.array(c["cmd"]),c["t"],c["substeps"],c["edge"],c["peak_obstacle_force_N"]),c["numeric_peak"],c["max_contact"],np.array(c["warnings"]))
        e=m.build(cache,m.fetch_reference(ref),row["seed"]);m.restore_snap(e,sn)
        before=m.snapshot(e)[0].copy()
        x=m.info_feature(e,c["snag_leg"]);np.testing.assert_array_equal(m.snapshot(e)[0],before)
        actor=m.load(ROOT/"models/terrain_snag_release_v17.npz");self.assertEqual(actor(x),c["actions"][2])
        for k in (0,2):
            q=m.rollout(e,sn,c["snag_leg"],c["actions"][k])
            repeat=m.rollout(e,sn,c["snag_leg"],c["actions"][k])
            expected=c["branches"][k]
            assert_native_replay(self,q,repeat,expected,
                discrete=("mode","status","risk","numerical_valid","success","snag_leg","terminal_clear_controls","strip_rear_clear","native_substeps","nonzero_residual_controls","support_defers"),
                numeric={"progress_m":.001,"mean_snag_N":1.,"peak_snag_N":1.,"snag_impulse_20ms_Ns":.1,"peak_normal_substep_N":1.,"peak_body_edge_m":.001,"peak_obstacle_force_N":1.,"released_s":.020001,"progress_s":.020001})
            np.testing.assert_allclose(q["end_xy"],expected["end_xy"],rtol=0.,atol=.001)
        skill=m.SnagSkill(mode=2);m.restore_snap(e,sn);skill.start(e,c["snag_leg"])
        before=m.snapshot(e)[0].copy();cmd,delta=skill.control(e,e.cmd)
        np.testing.assert_array_equal(m.snapshot(e)[0],before)
        self.assertTrue(np.all(np.abs(delta)<=m.LIMIT+1e-12))
        self.assertEqual(np.count_nonzero(delta[np.arange(12)//3!=c["snag_leg"]]),0)
if __name__=="__main__":unittest.main()
