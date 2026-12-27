# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
import numpy as np
from training_public import terrain_response_horizon_v109 as t

class HorizonTests(unittest.TestCase):
    def assert_numeric_archive(self,a,b):
        if isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for k in a:self.assert_numeric_archive(a[k],b[k])
        elif isinstance(a,list):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_numeric_archive(x,y)
        elif isinstance(a,float):self.assertAlmostEqual(a,b,places=11)
        else:self.assertEqual(a,b)
    def test_archive(self):
        root=t.t.ROOT/'evidence/response_horizon_v109';allrows={}
        for stage,n in [('v109',24),('v110',24),('v111',48)]:
            rows=[r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];allrows[stage]=rows
            self.assertIn(len(rows),(n,n+24) if stage=='v111' else (n,))
            self.assert_numeric_archive(t.summarize(rows),json.loads((root/f'{stage}_summary.json').read_text()))
            for r in rows:
                ss=r['entry']['snapshots'];self.assertLessEqual(len(ss),t.MAX_SNAP)
                for s in ss:
                    a,b,c,d=s['branches'];self.assertEqual(a,d)
                    self.assertEqual([q['delta'] for q in (a,b,c,d)],[0.,-t.PULSE,t.PULSE,0.])
                    self.assertTrue(all(q['start']==s['state_sha256'] for q in (a,b,c,d)))
                    self.assertEqual(a['trace'][0][t.I['sha']],s['parent_next_sha256'])
                    self.assertEqual(a['trace'][0][t.I['status']],s['parent_next_status'])
                    for q in (a,b,c,d):self.assertTrue(1<=q['steps']<=t.H*10)
                    for h in t.DUR:
                        if t.triplet(s,h) is not None:self.assertTrue(all(t.horizon_valid(q,h) for q in (a,b,c)))
        self.assertFalse({r['seed'] for r in allrows['v109']}&{r['seed'] for r in allrows['v110']+allrows['v111']});self.assertFalse({r['seed'] for r in allrows['v110']}&{r['seed'] for r in allrows['v111']})
        from training_public import terrain_response_horizon_audit_v111 as audit
        self.assert_numeric_archive({k:audit.audit(rows) for k,rows in allrows.items()},json.loads((root/'v111_drift_audit.json').read_text()))
        h=t.choose(t.summarize(allrows['v110']));self.assertEqual(h,json.loads((root/'admission.json').read_text())['selected_ticks'])
        decision=json.loads((root/'decision.json').read_text());self.assertEqual(decision['selected_ticks'],h);self.assertFalse(decision['promoted'])
        self.assertEqual(decision['decision'],t.t.decision([r for r in allrows['v111'] if r['surface']=='obstacle'],'sustained') if h else None)
    def test_native_frozen_parity(self):
        cache=t.t.ensure_assets(t.t.ROOT/'.asset_cache');ref=t.t.fetch_reference(cache/'rough_reference_v04')
        a=t.v37.worker((cache,ref,111000,'nominal','recovery'))
        b=t.worker((cache,ref,111000,'nominal','obstacle','frozen','test',0));self.assertGreater(len(b['entry']['snapshots']),0)
        for k in ('arm','entry','split','first_arm','surface'):a.pop(k,None);b.pop(k,None)
        self.assertEqual(a,b)
    def test_reject_subcentimeter(self):
        group={'complete':10,'snapshots':10,'meaningful_margin':0,'new_adverse':0}
        by={d:{str(h):group for h in t.DUR} for d in t.t.DOMAINS}
        self.assertEqual(t.choose({'surfaces':{'obstacle':{'groups':by}}}),0)
if __name__=='__main__':unittest.main()
