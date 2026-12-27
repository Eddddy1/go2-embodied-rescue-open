# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
import numpy as np
from training_public import terrain_counterfactual_v106 as t

class CounterfactualTests(unittest.TestCase):
    def test_pulse_bounds(self):
        c=np.array([.4,.04,.1]);psi=.13
        np.testing.assert_equal(t.pulse(c,psi,0),c)
        a=t.pulse(c,psi,t.PULSE)
        self.assertAlmostEqual((t.rot(psi)@(a[:2]-c[:2]))[0],0.,places=9)
        self.assertAlmostEqual((t.rot(psi)@(a[:2]-c[:2]))[1],t.PULSE,places=9)
        self.assertEqual(a[2],c[2])
    def test_native_frozen_parity(self):
        cache=t.t.ensure_assets(t.t.ROOT/'.asset_cache');ref=t.t.fetch_reference(cache/'rough_reference_v04')
        a=t.v37.worker((cache,ref,108000,'nominal','recovery'))
        b=t.worker((cache,ref,108000,'nominal','frozen','test'))
        self.assertGreater(len(b['entry']['snapshots']),0)
        for k in ('arm','entry','split','first_arm'):a.pop(k,None);b.pop(k,None)
        self.assertEqual(a,b)
    def test_archive(self):
        root=t.t.ROOT/'evidence/counterfactual_v106'
        allrows={}
        for stage,n in [('v106',20),('v107',16),('v108',32)]:
            rows=[r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];allrows[stage]=rows
            self.assertIn(len(rows),(n,2*n) if stage=='v108' else (n,))
            self.assertEqual(t.summarize(rows),json.loads((root/f'{stage}_summary.json').read_text()))
            for r in rows:
                for snap in r['entry']['snapshots']:
                    a,b,c,d=snap['branches'];self.assertEqual(a,d)
                    self.assertEqual([x['delta'] for x in (a,b,c,d)],[0.,-t.PULSE,t.PULSE,0.])
                    self.assertTrue(all(q['initial']==snap['state_sha256'] for q in (a,b,c,d)))
                    self.assertEqual(a['trace'][0]['signature'],snap['parent_next_sha256'])
                    self.assertEqual(a['trace'][0]['status'],snap['parent_next_status'])
                    for q in (a,b,c,d):self.assertTrue(1<=q['steps']<=50)
        for a,b in [('v106','v107'),('v106','v108'),('v107','v108')]:
            self.assertFalse({r['seed'] for r in allrows[a]}&{r['seed'] for r in allrows[b]})
        q=t.qualify(t.summarize(allrows['v107']));self.assertEqual(q,json.loads((root/'admission.json').read_text())['admitted'])
        from training_public import terrain_counterfactual_audit_v108 as audit
        self.assertEqual({k:audit.audit(rows) for k,rows in allrows.items()},json.loads((root/'v108_response_audit.json').read_text()))
        decision=json.loads((root/'decision.json').read_text());self.assertEqual(decision['admitted'],q);self.assertFalse(decision['promoted'])
        self.assertEqual(decision['decision'],t.t.decision(allrows['v108'],'pulse') if q else None)
if __name__=='__main__':unittest.main()
