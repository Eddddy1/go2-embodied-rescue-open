# SPDX-License-Identifier: Apache-2.0
import unittest,json
from training_public import terrain_early_contact_v49 as r
class EarlyContact(unittest.TestCase):
    def test_candidate_thresholds(self):
        self.assertEqual(set(r.PARAMS),set(r.MODES[2:]))
        for p in r.PARAMS.values():
            self.assertLess(p['max_nonfoot'],r.v40.C['nonfoot_N'])
            self.assertGreater(p['min_area'],0)
        groups=[set(sum(s.values(),[])) for s in r.FRESH.values()]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
    def test_archive(self):
        src=r.ROOT/'evidence/early_contact_v49';j=json.loads((src/'summary.json').read_text());sel=j['selection']['selected'];self.assertFalse(j['promoted'])
        for s in r.FRESH:
            arms=r.MODES if s=='train' else ('old_reverse','v40',sel)
            z={a:r.v43.read(src,s,a) for a in arms};b=z['old_reverse'];common=[all(x[i]['numeric_valid'] for x in z.values()) for i in range(len(b))]
            self.assertEqual(sum(common),j['split'][s]['common_n'])
            for a,x in z.items():
                self.assertTrue(r.v30.match_setup(x,b))
                self.assertEqual(r.v40.metrics(x),j['split'][s]['all'][a])
                self.assertEqual(r.local(x),j['split'][s]['local'][a])
                self.assertEqual(r.v40.metrics([q for q,c in zip(x,common) if c]),j['split'][s]['common'][a])
                for q,p in zip(x,b):
                    self.assertEqual(q['first_trace_sha256'],p['first_trace_sha256'])
                    if a not in r.PARAMS:continue
                    d=q.get('second_controller') or {}
                    for e in d.get('early',[]):
                        self.assertLess(e['nonfoot'],r.PARAMS[a]['max_nonfoot'])
                        self.assertEqual(e['other_loaded'],3)
                        self.assertGreaterEqual(e['rise'],r.PARAMS[a]['min_rise'])
                        self.assertGreaterEqual(e['area'],r.PARAMS[a]['min_area'])
        gate=all(r.v40.gate(j['split'][s][q][sel],j['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40'))
        self.assertEqual(gate,j['gate'])
if __name__=='__main__':unittest.main()
