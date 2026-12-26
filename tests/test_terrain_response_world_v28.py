import unittest
import numpy as np
import torch
from training_public import terrain_response_world_v28 as v
class ResponseTests(unittest.TestCase):
    def test_fresh_domain_seed_separation(self):
        s=[n for a in v.SEEDS.values() for b in a.values() for n in b]
        old=[n for a in v.w24.SEEDS.values() for b in a.values() for n in b]+[n for b in v.v25.FRESH.values() for n in b]
        self.assertEqual(len(s),len(set(s)));self.assertFalse(set(s)&set(old))
    def test_zero_head_parity_and_grad(self):
        b=v.v25.load_model(v.ROOT/'models/terrain_residual_world_v25.npz');m=v.ResponseWorld(b)
        s=torch.zeros(3,63);s[:,3]=1;s[:,37:41]=torch.tensor([-.3,.3,-.2,.2]);a=torch.zeros(3,12);c=torch.ones(3,7)
        x,l=b(s,a,c);y,z=m(s,a,c);torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6);torch.testing.assert_close(l,z)
        y.square().mean().backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.head.parameters()));self.assertTrue(all(p.grad is None for p in b.parameters()))
    def test_checkpoint_finite(self):
        p=v.ROOT/'models/terrain_response_world_v28.npz'
        if not p.exists():return
        m=v.load_model(p);s=np.zeros((2,63),np.float32);s[:,3]=1;y,l=m.predict(s,np.zeros((2,12),np.float32),np.ones((2,7),np.float32));self.assertTrue(np.isfinite(y).all());np.testing.assert_allclose(np.linalg.norm(y[:,3:7],axis=1),1,atol=1e-5)
    def test_native_archive_strata_and_gate(self):
        import json
        from collections import Counter
        from training_public.terrain_response_world_pack_v28 import read_courses,read_pairs
        root=v.ROOT/'evidence/response_world_v28'
        if not root.exists():return
        j=json.loads((root/'summary.json').read_text())
        for split in ('train','test'):
            eps=read_courses(root/split);pairs=read_pairs(root/split)
            self.assertEqual(v.counts(eps,pairs),j[split+'_native'])
            self.assertEqual(Counter((p['loaded'],p['transition']) for p in pairs),{(l,t):60 for l in (False,True) for t in (False,True)})
            for q in pairs:
                np.testing.assert_array_equal(q['minus']['state'][0],q['plus']['state'][0])
                np.testing.assert_allclose(q['plus']['requested'][:,q['joint']]-q['minus']['requested'][:,q['joint']],.08,atol=1e-12)
                self.assertTrue(np.all(np.abs(q['plus']['action'][:,q['joint']]-q['minus']['action'][:,q['joint']])<=.080000001))
        self.assertTrue(j['action_response_gate']);self.assertFalse(j['state_gate']);self.assertFalse(j['qualified'])
if __name__=='__main__':unittest.main()
