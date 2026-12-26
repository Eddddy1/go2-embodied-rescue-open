# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
import json
from pathlib import Path
from training_public.terrain_world_screen_pack_v24 import unpack
import numpy as np
import torch
from training_public import terrain_world_screen_v24 as w

class WorldScreenTest(unittest.TestCase):
    def test_seed_groups_and_domain_parity(self):
        groups=[set(n for ns in by.values() for n in ns) for by in w.SEEDS.values()]
        self.assertTrue(all(a.isdisjoint(b) for i,a in enumerate(groups) for b in groups[i+1:]))
        self.assertTrue(all({n%2 for n in ns}=={0,1} for by in w.SEEDS.values() for ns in by.values()))
    def test_native_risk_window_and_ranking(self):
        z={'action':np.zeros((12,12)), 'risk':np.array([0]*11+[2])}
        self.assertEqual(w.label_windows(z),[(0,8,0),(4,8,1),(8,4,1)])
        d=w.rank_metrics([.2,.9,.8,.1],[0,1,1,0]);self.assertEqual(d['caught'],2);self.assertEqual(d['auc'],1.0)
    def test_model_shapes_and_finite_gradients(self):
        m=w.Dynamics();s=torch.zeros(4,w.NSTATE);a=torch.zeros(4,w.NACTION);c=torch.zeros(4,w.NCOND)
        for _ in range(w.HORIZON):s,r=m(s,a,c)
        (s.square().mean()+r.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()));self.assertEqual(s.shape,(4,w.NSTATE))
    def test_barrier_precontact(self):
        x=np.zeros((2,w.NSTATE));x[:,w.XLO]=-1.;x[:,w.XHI]=-.5;x[:,w.YLO]=[-.5,-.79];x[:,w.YHI]=[.5,.5]
        p=w.barrier(x);self.assertEqual(p[0],0.);self.assertGreater(p[1],0.)
    def test_published_archive_and_checkpoint(self):
        archive=w.ROOT/'evidence/world_screen_v24'
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(unpack(archive,Path(folder)),100)
            idx=json.loads((Path(folder)/'index.json').read_text())
            self.assertEqual(len({r['sha256'] for r in idx.values()}),60)
            for r in idx.values():
                with np.load(Path(folder)/r['file'],allow_pickle=False) as z:
                    self.assertEqual(len(z['state']),len(z['action'])+1)
                    self.assertTrue(all(np.isfinite(z[k]).all() for k in z.files))
                    self.assertEqual(int(z['elapsed'].sum()),r['receipt']['native_substeps'])
        net,norm=w.load_world(w.ROOT/'models/terrain_world_screen_v24.npz')
        self.assertTrue(np.isfinite(norm['xs']).all());self.assertEqual(len(norm['xm']),w.NSTATE)
        with torch.no_grad():
            s,r=net(torch.zeros(1,w.NSTATE),torch.zeros(1,w.NACTION),torch.zeros(1,w.NCOND))
            self.assertTrue(torch.isfinite(s).all() and torch.isfinite(r).all())
if __name__=='__main__':unittest.main()
