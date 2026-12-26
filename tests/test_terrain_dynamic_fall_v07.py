# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model,policy_session
from training_public.terrain_dynamic_fall_v07 import C,Rig,collect_case,digest,STATE
from training_public.terrain_getup_student_v06 import load
class DynamicFallTests(unittest.TestCase):
    def test_groups(self):
        groups=[set(C[k]) for k in ("train","dagger","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertFalse(set.union(*groups)&set(range(60600,61000)))
    def test_model(self):
        for k in ("terrain_dynamic_recovery_v07.npz","terrain_dynamic_bc_v07.npz","terrain_dynamic_dagger_v07.npz"):
            m=load(ROOT/"models"/k);self.assertEqual(m(torch.zeros(1,45)).shape,(1,12))
    def test_native_state_capture(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists() or not (cache/"policy/exported/policy.onnx.data").exists():self.skipTest("run benchmark.fetch_assets first")
        m=make_model("open",cache);p=policy_session(cache);row,state,hit,hist,act,wrench,settle=collect_case(m,p,70901,1,"open")
        self.assertEqual(len(hist),len(act));self.assertEqual(len(hist),len(wrench));self.assertEqual(digest(state),row["state_sha256"])
        s=Rig(m);s.restore(state);np.testing.assert_array_equal(s.capture(),state)
        if row["fall_step"] is not None:
            self.assertEqual(len(settle),C["settle_steps"]);self.assertTrue((s.d.xfrc_applied==0).all());self.assertTrue((s.d.ctrl==0).all())
if __name__=="__main__":unittest.main()
