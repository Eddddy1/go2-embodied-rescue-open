# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest,numpy as np
from training_public import nav_memory_v64 as r
class NavMemory(unittest.TestCase):
    def test_path_and_measurement(self):
        blocked=np.zeros((5,5),bool);blocked[1:4,2]=True
        path=r.pathfind(blocked,np.ones((5,5)),(2,0),(2,4))
        self.assertTrue(path);self.assertTrue(all(not blocked[c] for c in path))
        self.assertEqual(path[0],(2,0));self.assertEqual(path[-1],(2,4))
        c=r.GridController(True);scan=np.full(72,4.);scan[0]=2.
        c.update(scan,np.zeros(2),0.);hits=c.evidence.copy();self.assertTrue((hits>=2).any())
        c.update(np.full(72,4.),np.zeros(2),0.);self.assertTrue((c.evidence>=2).any())
        c2=r.GridController(False);c2.update(scan,np.zeros(2),0.);c2.update(np.full(72,4.),np.zeros(2),0.)
        self.assertFalse((c2.evidence>=2).any())
    def test_native_identity_hook(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.ROOT/'.asset_cache')
        m=r.v3.model_scene(cache,'v64_identity',np.zeros((0,6)),np.array([3.8,0.]))
        a=r.old.rollout(m,policy_session(cache),None,'identity',64210,'heuristic',timeout_s=1.)
        receipt={}
        b=r.old.rollout(m,policy_session(cache),None,'identity',64210,'heuristic',timeout_s=1.,navigation_override=lambda s,p,y,g,c:c,physics_receipt=receipt)
        self.assertEqual(a,b);self.assertEqual(receipt['native_steps'],500)
    def test_archive(self):
        root=r.ROOT/'evidence/nav_memory_v64';j=json.loads((root/'summary.json').read_text());sets=[set(s) for s in r.GROUPS.values()]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)));self.assertFalse(j['promoted'])
        probe=json.loads((root/'velocity_probe.json').read_text());self.assertEqual(len(probe),15)
        self.assertTrue(all(x['numeric_valid'] and not any(x['warnings']) for x in probe))
        for g,seeds in r.GROUPS.items():
            rows=json.loads(gzip.decompress((root/(g+'.json.gz')).read_bytes()))
            self.assertEqual(len(rows),len(seeds)*len(r.MODES))
            self.assertEqual(r.summarize(rows),j['results'][g])
            for s in seeds:
                paired=[a for a in rows if a['layout_seed']==s];self.assertEqual(set(a['mode'] for a in paired),set(r.MODES))
                self.assertEqual(len(set(a['seed'] for a in paired)),1)
                for a in paired:
                    self.assertTrue(a['numeric_valid']);self.assertFalse(any(a['warnings']))
                    self.assertAlmostEqual(a['native_steps']*a['dt_s'],a['duration_s'],places=3)
                    self.assertIsNotNone(a['oracle_grid_path_m'])
