# SPDX-License-Identifier: Apache-2.0
import unittest,lzma,json
from pathlib import Path
import numpy as np
from training_public import terrain_corridor_route_v27 as r

class CorridorRouteTests(unittest.TestCase):
    def test_split_and_passage_geometry(self):
        a={k for ids in r.SEEDS['validation'].values() for k in ids};b={k for ids in r.SEEDS['test'].values() for k in ids}
        self.assertTrue(a.isdisjoint(b));self.assertEqual(len(a),10);self.assertEqual(len(b),20)
        self.assertAlmostEqual(r.UP[1]-r.UP[0],.66);self.assertAlmostEqual(r.LOW[1]-r.LOW[0],.58)
        self.assertLess(r.GAP_X[0],r.GAP_X[1]);self.assertTrue(all({n%2 for n in ids}=={0,1} for by in r.SEEDS.values() for ids in by.values()))
    def test_projection_near_edge(self):
        lo=np.array([1.6,-.77,0]);hi=np.array([2.3,-.31,.5])
        self.assertGreaterEqual(r.project_velocity(-.25,lo,hi,r.LOW),-.0251)
        self.assertLessEqual(r.project_velocity(.25,lo,hi,r.LOW),.28)
        self.assertGreater(r.bounds_margin(lo,hi,r.GAP_X,0),0)
        self.assertLess(r.bounds_margin(lo,hi,r.UP),0)
    def test_saved_paired_budget_and_gate(self):
        out=r.ROOT/'evidence/corridor_route_v27';summary=json.loads((out/'summary.json').read_text());self.assertFalse(summary['promoted'])
        for s in r.SEEDS:
            by={a:json.loads(lzma.decompress((out/f'{s}_{a}.json.xz').read_bytes())) for a in r.ARMS}
            self.assertTrue(all(r.v21.matched(by['baseline'],by[a]) for a in r.ARMS[1:]))
            for a in r.ARMS[2:]:
                for t in by[a]:
                    self.assertLessEqual(t['cross_controls']+t['second_controls'],r.MAX_SECOND)
                    self.assertEqual(t['first_substeps']+t['cross_substeps']+t['second_substeps']+t['goal_return_substeps'],t['native_substeps'])
                    if a=='upper_crossover' and not t['cross_success']:self.assertFalse(t['second_success'])
                    if t['success']:self.assertGreaterEqual(t['goal_stable_controls'],15)
if __name__=='__main__':unittest.main()
