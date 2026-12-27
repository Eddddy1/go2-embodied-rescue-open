# SPDX-License-Identifier: Apache-2.0
import json,unittest
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_distance_certificate_v153 import extent,separation
from training_public.terrain_exit_frame_audit_v153 import audit

ROOT=Path(__file__).resolve().parents[1]/"evidence"
class ClearanceProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dirs=[ROOT/n for n in ("terrain_v151_design","terrain_v152_validation","terrain_v153_certificate")]
        cls.q={k:v for p in cls.dirs for k,v in audit(p).items()}
    def test_primitive_support(self):
        box=int(mj.mjtGeom.mjGEOM_BOX);cyl=int(mj.mjtGeom.mjGEOM_CYLINDER)
        self.assertAlmostEqual(extent(box,np.array([1.,2.,3.]),np.eye(3),np.array([1.,0.,0.])),1.)
        self.assertAlmostEqual(extent(cyl,np.array([.2,.3,0.]),np.eye(3),np.array([0.,0.,1.])),.3)
        self.assertAlmostEqual(extent(cyl,np.array([.2,.3,0.]),np.eye(3),np.array([1.,0.,0.])),.2)
    def test_projection_is_conservative(self):
        m=mj.MjModel.from_xml_string("""<mujoco><worldbody><geom name="a" type="cylinder" size=".2 .3" pos="0 0 0"/><geom name="b" type="box" size=".1 .4 .4" pos=".5 0 0"/></worldbody></mujoco>""")
        d=mj.MjData(m);mj.mj_forward(m,d)
        self.assertAlmostEqual(separation(m,d,0,1,[1.,0.,0.]),.2,places=9)
        self.assertEqual(separation(m,d,0,1,[0.,0.,1.]),0.)
        self.assertEqual(separation(m,d,0,1,[0.,0.,0.]),0.)
    def test_actual_fail_closed_unchanged(self):
        for split,n in (("design",16),("validation",24),("certificate",16),("certificate2",16)):
            q=self.q[split]
            self.assertEqual(q["n"],n);self.assertEqual(q["numeric_valid"],n)
            self.assertEqual(q["steps"],2100*n);self.assertEqual(q["queries"],20*q["steps"])
            for a in q["variants"].values():
                self.assertEqual(a["strict"],0);self.assertEqual(a["actual_support"],a["n"])
                self.assertEqual(a["old_gate"],0);self.assertEqual(a["max_nonfoot_N"],0.)
                self.assertEqual(a["status"],{"SUPPORT_TRANSFER_REJECT":a["n"]})
    def test_certificate_is_diagnostic_not_release(self):
        for split in ("certificate","certificate2"):
            for a in self.q[split]["variants"].values():
                self.assertEqual(a["diagnostic_cert_pass"],8)
                self.assertGreaterEqual(a["cert_nf_min"],.005);self.assertGreaterEqual(a["cert_prefix_min"],.005)
                self.assertEqual(a["actual_cert_native_queries"],4320)
                self.assertEqual(a["support_axes"],73440)
                self.assertEqual(a["strict"],0)
                self.assertEqual(a["recomputed_projections"],4320 if split=="certificate2" else 0)
                self.assertLess(a["max_recompute_error_m"],1e-10)
                self.assertLess(a["projection_minus_positive_raw"],1e-10)
    def test_summary_matches(self):
        for p in self.dirs:
            q=json.loads((p/"summary.json").read_text())
            for split,r in q.items():
                for k in ("n","steps","numeric_valid","queries"):
                    self.assertEqual(r[k],self.q[split][k])
                for variant,old in r["variants"].items():
                    actual=self.q[split]["variants"][variant]
                    for key,expected in old.items():
                        if key in ("max_recompute_error_m","projection_minus_positive_raw") and expected is not None:
                            # Cross-runner BLAS operation ordering can differ by
                            # machine epsilon; the physical 5 mm predicate,
                            # counts and archived margins stay exact.
                            self.assertAlmostEqual(actual[key],expected,delta=1e-10)
                        else:self.assertEqual(actual[key],expected)
