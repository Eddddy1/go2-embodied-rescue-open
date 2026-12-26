# SPDX-License-Identifier: Apache-2.0
import json,unittest,numpy as np
from training_public import support_redundant_sensor_v61 as r
from training_public import support_residual_v58 as prev
class RedundantSensor(unittest.TestCase):
    def test_factorial_identity(self):
        rng=np.random.default_rng(61)
        v=np.stack([rng.uniform(-.09,.07,(2,3,len(r.T),len(r.S))),rng.integers(0,2,(2,3,len(r.T),len(r.S)))],axis=-1).astype(np.float32)
        ref=np.array([.34,1.],np.float32);third=v[0].copy()
        a=r.arms(v,ref,np.array([.38,0.],np.float32),third)
        np.testing.assert_array_equal(a[0][0],r.fuse(v));np.testing.assert_array_equal(a[0][0],a[1][0]);np.testing.assert_array_equal(a[2][0],a[3][0])
        b=r.shifted(v,.03);np.testing.assert_array_equal(b[...,1],v[...,1])
        np.testing.assert_allclose(b[...,0][v[...,1]>0],v[...,0][v[...,1]>0]+.03,atol=1e-7)
    def test_exact_archive_and_groups(self):
        d=r.ROOT/'evidence/support_redundant_sensor_v61';report=json.loads((d/'summary.json').read_text())
        s=[set(g) for g in r.GROUPS.values()];self.assertEqual(len(set.union(*s)),sum(map(len,s)))
        self.assertFalse(set.union(*s)&set.union(*(set(g) for g in prev.GROUPS.values())))
        m,mn,sd=r.v3.load_weights(r.ROOT/'models/support_v03_dual_weights.npz')
        for group,seeds in r.GROUPS.items():
            q=r.read(d/group);receipt=json.loads((d/group/'manifest.json').read_text())
            self.assertEqual(set(q['scene']),set(seeds));self.assertEqual(len(q['scene']),len(seeds)*100)
            self.assertTrue(np.all(q['counts'][:,0,0]==9));self.assertTrue(np.all(q['counts'][:,1,0]==3*len(r.T)*len(r.S)))
            np.testing.assert_array_equal(q['ref'][:,0],q['ref'][:,2]);np.testing.assert_array_equal(q['ref'][:,1],q['ref'][:,3])
            for mode in r.MODES:
                ix=np.array(receipt['audit_indices'])
                np.testing.assert_allclose(r.v3.predict(m,q[mode+'_x'],mn,sd),q[mode+'_prob'][ix],atol=2e-5,rtol=1e-4)
        for groups,key in [(r.CAL,'calibration'),(r.TEST,'tests')]:
            recomputed=r.evaluate(d,groups)
            self.assertEqual(recomputed,report[key])
        self.assertEqual(report['qualified_test'],{m:r.qualified(report['tests'],m) for m in r.MODES})
        self.assertFalse(report['promoted'])
