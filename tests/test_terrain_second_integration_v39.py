# SPDX-License-Identifier: Apache-2.0
import hashlib,json,unittest
from pathlib import Path
from training_public import terrain_second_integration_v39 as r
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_branch_ranker_v38 as v38
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.out=r.ROOT/'evidence/second_integration_v39'
        self.summary=json.loads((self.out/'summary.json').read_text())
    def test_independent_cohorts_and_frozen_source(self):
        s=[{n for v in x.values() for n in v} for x in r.SEEDS.values()]
        a=[{n for v in x.values() for n in v} for x in [v37.DEV,*v37.SEEDS.values(),*v38.SEEDS.values()]]
        self.assertEqual([len(x) for x in s],[14,28])
        self.assertFalse(s[0]&s[1])
        self.assertFalse(set.union(*s)&set.union(*a))
        self.assertEqual(self.summary['v32_weight_sha256'],hashlib.sha256(r.v36.WEIGHT.read_bytes()).hexdigest())
        self.assertEqual(self.summary['v37_source_sha256'],hashlib.sha256(Path(v37.__file__).read_bytes()).hexdigest())
        self.assertEqual(self.summary['parameters'],v37.C)
        self.assertFalse(self.summary['promoted'])
    def test_all_matching_and_exact_first_handoff(self):
        for split,n in [('validation',14),('test',28)]:
            a={k:r.read_rows(self.out,split,k) for k in r.ARMS}
            self.assertTrue(all(len(x)==n for x in a.values()))
            self.assertTrue(all(r.v30.match_setup(a['baseline'],x) for x in a.values()))
            for x,y in [('v32_terminal','v32_lower'),('v32_recovery','v32_lower'),('slip_recovery','inward_slip')]:
                for q,z in zip(a[x],a[y]):
                    self.assertEqual([q[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff')],[z[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff')])
                    self.assertLessEqual(q['second_controls'],480)
                    self.assertLessEqual(q['goal_return_substeps'],2500)
                    if q['success']:
                        self.assertEqual(q['goal_stable_controls'],15)
            common=[all(a[k][i]['numeric_valid'] for k in a) for i in range(n)]
            summary=self.summary['summary'][split]
            self.assertEqual(sum(common),summary['common_n'])
            self.assertEqual(sum(z['native_substeps'] for x in a.values() for z in x),summary['native_substeps'])
            for k,x in a.items():
                self.assertEqual(r.metrics(x),summary['all'][k])
                self.assertEqual(r.metrics([z for z,ok in zip(x,common) if ok]),summary['common'][k])
    def test_gate_recomputed(self):
        for a in r.NEW_ARMS:
            for key,fn in [('gates',r.v30.gate),('scoped_second_gates',v37.second_gate)]:
                expected=all(fn(self.summary['summary'][s][q][a],self.summary['summary'][s][q][b]) for s in r.SEEDS for q in ('all','common') for b in r.BASE_ARMS)
                self.assertEqual(self.summary[key][a],expected)
if __name__=='__main__':unittest.main()
