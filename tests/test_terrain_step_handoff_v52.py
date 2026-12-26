# SPDX-License-Identifier: Apache-2.0
import unittest,json,numpy as np
from training_public import terrain_step_handoff_v52 as r
class StepHandoff(unittest.TestCase):
    def test_frozen_bounds(self):
        self.assertGreater(r.C['min_vx'],0)
        self.assertEqual(r.C['max_nonfoot'],12.)
        groups=[set(sum(s.values(),[])) for s in r.FRESH.values()]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
    def test_archive(self):
        src=r.ROOT/'evidence/step_handoff_v52';j=json.loads((src/'summary.json').read_text());sel=j['selection']['selected']
        self.assertFalse(j['promoted'])
        for s in r.FRESH:
            arms=r.MODES if s=='train' else ('old_reverse','v40','early_strict',sel)
            z={a:r.v43.read(src,s,a) for a in arms};b=z['old_reverse'];common=[all(x[i]['numeric_valid'] for x in z.values()) for i in range(len(b))]
            self.assertEqual(sum(common),j['split'][s]['common_n'])
            for a,x in z.items():
                self.assertTrue(r.v30.match_setup(x,b))
                self.assertEqual(r.v40.metrics(x),j['split'][s]['all'][a])
                self.assertEqual(r.local(x),j['split'][s]['local'][a])
                self.assertEqual(r.v40.metrics([q for q,c in zip(x,common) if c]),j['split'][s]['common'][a])
                for q,p in zip(x,b):
                    self.assertEqual(q['first_trace_sha256'],p['first_trace_sha256'])
                    d=q.get('second_controller') or {};e=d.get('handoff_events',[])
                    if e:self.assertEqual(d['foot_skill']['status'],'STRICT_STEP_SUCCESS')
                    for n in e:
                        if n['event']!='command':continue
                        self.assertGreaterEqual(n['margin'],r.C['min_margin'])
                        self.assertLess(n['nonfoot'],r.C['max_nonfoot'])
                        self.assertGreaterEqual(n['loaded'],2)
                        if n['raw'][0]>r.C['min_vx']:self.assertGreaterEqual(n['command'][0],r.C['min_vx']-1e-7)
                    for n in d.get('handoff_trace',[]):
                        self.assertTrue(np.isfinite(n['effective_target']).all())
        gate=all(r.v40.gate(j['split'][s][q][sel],j['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40','early_strict'))
        self.assertEqual(gate,j['gate'])
if __name__=='__main__':unittest.main()
