# SPDX-License-Identifier: Apache-2.0
import unittest,json,numpy as np
from training_public import terrain_support_replant_v46 as r
class SupportReplant(unittest.TestCase):
    def test_geometry_and_splits(self):
        self.assertAlmostEqual(r.area([[0,0],[.1,0],[0,.2]]),.01)
        self.assertEqual(r.area([[0,0],[1,0],[2,0]]),0)
        groups=[set(sum(s.values(),[])) for s in r.FRESH.values()]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertGreater(r.CFG['min_area'],0)
        self.assertIs(r.BASE_RELEASE,r.v40.Release)
    def test_receipts(self):
        src=r.ROOT/'evidence/support_replant_v46';j=json.loads((src/'summary.json').read_text());sel=j['selection']['selected'];self.assertFalse(j['promoted'])
        for s in r.FRESH:
            arms=r.MODES if s=='train' else ('old_reverse','v40','center',sel)
            rows={a:r.v43.read(src,s,a) for a in arms};b=rows['old_reverse']
            common=[all(z[i]['numeric_valid'] for z in rows.values()) for i in range(len(b))]
            self.assertEqual(sum(common),j['split'][s]['common_n'])
            for a,z in rows.items():
                self.assertTrue(r.v30.match_setup(z,b))
                self.assertEqual(r.v40.metrics(z),j['split'][s]['all'][a])
                self.assertEqual(r.local(z),j['split'][s]['local'][a])
                self.assertEqual(r.v40.metrics([x for x,c in zip(z,common) if c]),j['split'][s]['common'][a])
                for x,y in zip(z,b):
                    self.assertEqual(x['first_trace_sha256'],y['first_trace_sha256'])
                    f=(x.get('second_controller') or {}).get('foot_skill') or {};p=f.get('plan')
                    if not p or not p['chosen']:continue
                    q=p['chosen'];self.assertNotEqual(q['leg'],p['selected'])
                    self.assertLessEqual(p['initial_loads'][q['leg']],5.)
                    self.assertGreaterEqual(q['new_area'],r.CFG['min_area'])
                    self.assertGreaterEqual(q['new_area']+1e-12,p['initial_area']+r.CFG['min_area_gain'])
                    self.assertLessEqual(q['spread'],r.CFG['max_ground_spread'])
                    self.assertLessEqual(np.linalg.norm(np.array(q['goal'][:2])-q['original'][:2]),r.CFG['wide_reach']+1e-7)
                    for t in f['replant_trace']:
                        self.assertTrue(np.isfinite([t['goal_error'],t['load'],t['area'],t['nonfoot']]).all())
        gate=all(r.v40.gate(j['split'][s][q][sel],j['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40','center'))
        self.assertEqual(gate,j['gate'])
if __name__=='__main__':unittest.main()
