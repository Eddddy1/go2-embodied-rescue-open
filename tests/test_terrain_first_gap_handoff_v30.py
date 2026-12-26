# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from training_public import terrain_first_gap_v30 as r
from training_public import terrain_first_gap_handoff_v30 as h

class HandoffV30Tests(unittest.TestCase):
    def rows(self,split,arm):
        p=r.ROOT/'evidence/first_gap_v30'/f'{split}_{arm}.json.xz'
        return json.loads(lzma.decompress(p.read_bytes()))
    def test_exact_first_prefix_and_setup(self):
        for split in r.SEEDS:
            a=self.rows(split,'first_reacquire');b=self.rows(split,h.ARM);base=self.rows(split,'baseline')
            self.assertTrue(r.match_setup(base,b));self.assertTrue(r.v21.matched(a,b))
            for x,y in zip(a,b):
                for k in ('first_status','first_substeps','first_trace_sha256','handoff','first_feedback'):
                    self.assertEqual(x[k],y[k])
    def test_supplement_all_and_common_numeric(self):
        expected={'validation':(10,60403,6,2,1,5,1,10,8,4,2),
                  'test':(20,116335,10,4,2,10,0,18,18,10,4)}
        for split,exp in expected.items():
            rr={a:self.rows(split,a) for a in (*r.ARMS,h.ARM)};sup=rr[h.ARM]
            a=r.stats(sup)['all'];common=[all(rr[k][i]['numeric_valid'] for k in rr) for i in range(len(sup))]
            b=r.stats([x for i,x in enumerate(sup) if common[i]])['all']
            actual=(len(sup),sum(x['native_substeps'] for x in sup),a['first_pass'],a['goal_success'],a['contacts'],a['exits'],a['falls'],a['numeric_valid'],sum(common),b['first_pass'],b['goal_success'])
            self.assertEqual(actual,exp)
            self.assertFalse(r.gate(r.stats(sup),r.stats(rr['baseline'])))
            for x in sup:
                self.assertEqual(x['native_substeps'],x['first_substeps']+x['second_substeps']+x['goal_return_substeps'])
                if x['success']:self.assertGreaterEqual(x['goal_stable_controls'],15)
    def test_development_pilot_and_revision_retained(self):
        out=r.ROOT/'evidence/first_gap_v30'
        for key,total,success in [('development_pilot_first_only',130146,{'baseline':5,'first_feedback':3,'first_reacquire':3}),('development_first_only',122299,{'baseline':5,'first_feedback':5,'first_reacquire':5})]:
            rr=json.loads(lzma.decompress((out/(key+'.json.xz')).read_bytes()))
            self.assertEqual(len(rr),30);self.assertEqual(sum(x['native_substeps'] for x in rr),total)
            self.assertTrue(all(x['numeric_valid'] for x in rr))
            self.assertEqual({a:sum(x['status']=='SUCCESS' and x['arm']==a for x in rr) for a in success},success)
            rows={a:[x for x in rr if x['arm']==a] for a in success}
            self.assertTrue(all(r.match_setup(rows['baseline'],rows[a]) for a in rows))
    def test_selected_pair_receipts(self):
        def pick(a,s):return next(x for x in self.rows('test',a) if x['seed']==s)
        x=pick('baseline',30203);y=pick(h.ARM,30203);z=pick('first_reacquire',30203)
        self.assertEqual(x['first_status'],'BODY_CLEARANCE_EXIT');self.assertEqual(y['first_status'],'SUCCESS')
        self.assertTrue(y['success']);self.assertEqual(y['first_trace_sha256'],z['first_trace_sha256'])
        self.assertEqual(y['native_substeps'],8180);self.assertEqual(y['peak_obstacle_force_N'],0.)
        a=pick('baseline',30221);b=pick('first_feedback',30221)
        self.assertFalse(a['success']);self.assertTrue(b['success']);self.assertEqual(b['native_substeps'],8270)
        self.assertEqual(b['peak_obstacle_force_N'],0.)
if __name__=='__main__':unittest.main()
