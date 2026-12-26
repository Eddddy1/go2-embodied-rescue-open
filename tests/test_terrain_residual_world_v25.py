import unittest
import numpy as np
import torch,mujoco
from training_public import terrain_residual_world_v25 as v
class ResidualWorldTest(unittest.TestCase):
    def test_quaternion_integrator_matches_mujoco(self):
        q=np.array([.91,.2,-.1,.3],np.float64);q/=np.linalg.norm(q)
        w=np.array([.7,-.9,.2]);expected=q.copy();mujoco.mju_quatIntegrate(expected,w,v.DT)
        actual=v.quat_step(torch.tensor(q[None]),torch.tensor(w[None])).numpy()[0]
        np.testing.assert_allclose(actual,expected,atol=1e-12)
    def test_integrate_bounds_and_joint(self):
        s=torch.zeros(1,63);s[:,3]=1;s[:,19]=.5;s[:,25]=1.;s[:,37:41]=torch.tensor([-.3,.3,-.2,.2])
        q=v.integ(s,s[:,19:37])
        self.assertAlmostEqual(float(q[0,0]),.01,places=6);self.assertAlmostEqual(float(q[0,7]),.02,places=6)
        self.assertAlmostEqual(float(q[0,37]),-.29,places=6);self.assertAlmostEqual(float(q[0,41]),1.,places=6)
    def test_fresh_splits(self):
        ss=[s for a in v.FRESH.values() for s in a];old=[s for p in v.w24.SEEDS.values() for a in p.values() for s in a]
        self.assertFalse(set(ss)&set(old));self.assertEqual(len(ss),len(set(ss)))
        self.assertTrue(all({s%2 for s in a}=={0,1} for a in v.FRESH.values()))
    def test_checkpoint(self):
        p=v.ROOT/'models/terrain_residual_world_v25.npz'
        if not p.exists():return
        m=v.load_model(p);s=np.zeros((2,63),np.float32);s[:,3]=1
        y,r=m.predict(s,np.zeros((2,12),np.float32),np.ones((2,7),np.float32));self.assertEqual(y.shape,(2,63));self.assertTrue(np.isfinite(y).all());np.testing.assert_allclose(np.linalg.norm(y[:,3:7],axis=1),1,atol=1e-5)
    def test_archive_and_paired_gate(self):
        import json
        from training_public.terrain_residual_world_pack_v25 import read_courses,read_pairs
        root=v.ROOT/'evidence/residual_world_v25'
        if not root.exists():return
        j=json.loads((root/'summary.json').read_text());eps=read_courses(root);pairs=read_pairs(root)
        self.assertEqual(len(eps),20);self.assertEqual(len(pairs),172)
        for p in pairs:
            np.testing.assert_array_equal(p['minus']['state'][0],p['plus']['state'][0])
            np.testing.assert_allclose(p['plus']['action'][:,p['joint']]-p['minus']['action'][:,p['joint']],.08,atol=1e-12)
            self.assertTrue(np.all(p['minus']['elapsed']==10) and np.all(p['plus']['elapsed']==10))
        self.assertTrue(j['state_gate']);self.assertFalse(j['action_response_gate']);self.assertFalse(j['qualified'])
if __name__=='__main__':unittest.main()
