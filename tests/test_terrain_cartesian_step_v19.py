# SPDX-License-Identifier: Apache-2.0
import lzma,json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_cartesian_step_v19 as v
class CartesianStepTests(unittest.TestCase):
    def test_training_archive_and_numeric(self):
        groups=[set(v.C[k]) for k in ("train","validation","test_flat","test_pad")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        r=v.read_training(ROOT/"evidence/terrain_cartesian_step_training_v19_index.json")
        self.assertEqual(len(r["trials"]),16)
        model=v.load(ROOT/"models/terrain_cartesian_step_v19.npz")
        with np.load(ROOT/"evidence/terrain_cartesian_step_labels_v19.npz",allow_pickle=False) as z:
            self.assertEqual(v.digest(z["observations"]),r["obs_sha256"])
            self.assertEqual(v.digest(z["actions"]),r["actions_sha256"])
            self.assertTrue(np.all(z["actions"]==1))
            self.assertTrue(all(model(x)==1 for x in z["observations"]))
    def test_actual_pad_native_replay(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch pinned Go2 assets")
        rep=json.loads(lzma.decompress((ROOT/"evidence/terrain_cartesian_step_test_pad_v19.json.xz").read_bytes()))
        row=next(r for r in rep["trials"] if r["branches"][2]["success"])
        m,_,leg,status,*_=v.make_case(cache,row["seed"],True);self.assertEqual(status,"READY")
        s=np.asarray(row["state"],np.float64);self.assertEqual(v.digest(s),row["state_sha256"])
        r=v.Rig(m);r.restore(s);ids=np.array([v.mujoco.mj_name2id(m,v.mujoco.mjtObj.mjOBJ_GEOM,n) for n in v.LEGS]);c=v.CartesianStep(m,r.d,r.qa,r.va,ids)
        self.assertTrue(c.start(leg,1));before=r.capture();q=c.target();np.testing.assert_array_equal(before,r.capture());self.assertTrue(np.all(q>=c.lo) and np.all(q<=c.hi))
        for i in (0,1,2):
            old=row["branches"][i];actual=v.rollout(m,s,leg,old["profile"],old["mode"]);repeat=v.rollout(m,s,leg,old["profile"],old["mode"])
            assert_native_replay(self,actual,repeat,old,discrete=("success","risk","profile","mode","controls","native_substeps","unloaded","reached","dwell","min_other_all","min_other_after_unload","on_pad"),numeric={"max_lift_m":.001,"max_forward_m":.001,"final_forward_m":.001,"max_com_shift_m":.001,"three_support_fraction":.01,"peak_normal_N":1.,"nonfoot_peak_N":1.})
            np.testing.assert_allclose(actual["final_foot_xyz"],old["final_foot_xyz"],rtol=0,atol=.001)
if __name__=="__main__":unittest.main()
