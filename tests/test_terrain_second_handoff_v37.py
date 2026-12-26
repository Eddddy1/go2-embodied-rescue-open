# SPDX-License-Identifier: Apache-2.0
import hashlib,json,unittest
from training_public import terrain_second_handoff_v37 as r
class SecondHandoffTests(unittest.TestCase):
    def test_independent_seeds_and_limits(self):
        v=[set(sum(z.values(),[])) for z in (r.DEV,*r.SEEDS.values())]
        self.assertEqual([len(z) for z in v],[12,12,24])
        self.assertEqual(len(set.union(*v)),sum(map(len,v)))
        self.assertEqual(r.v27.MAX_SECOND,480);self.assertEqual(r.v27.MAX_GOAL,250)
        self.assertGreater(r.C['terminal_target_x'],r.v14.TARGET2)
        self.assertLessEqual(r.C['stall_attempts']*r.C['stall_duration'],36)
    def test_exact_matched_prefix_and_stage_budgets(self):
        root=r.ROOT/'evidence/second_handoff_v37'
        j=json.loads((root/'summary.json').read_text())
        self.assertFalse(j['promoted'])
        self.assertEqual(hashlib.sha256(r.WEIGHT.read_bytes()).hexdigest(),j['actor_sha256'])
        for s in ('dev',*r.SEEDS):
            rows={a:r.read_rows(root,s,a) for a in r.ARMS}
            base=rows['baseline'];common=[all(rows[a][i]['numeric_valid'] for a in r.ARMS) for i in range(len(base))]
            self.assertEqual(sum(common),j['split'][s]['common_n'])
            for a,z in rows.items():
                self.assertTrue(r.v30.match_setup(base,z))
                self.assertEqual(r.metrics(z),j['split'][s]['all'][a])
                self.assertEqual(r.metrics([x for x,ok in zip(z,common) if ok]),j['split'][s]['common'][a])
                for x in z:
                    m=x['second_measure'];self.assertEqual(sum(m['phase_controls'].values()),m['sample_count']);self.assertLessEqual(m['sample_count'],480)
                    if s=='dev':self.assertEqual(len(m['trace']),m['sample_count'])
                    self.assertEqual(x['native_substeps'],x['first_substeps']+x['second_substeps']+x['goal_return_substeps'])
                    if x['success']:self.assertGreaterEqual(x['goal_stable_controls'],15)
                    if a in r.ARMS[2:]:
                        d=x['second_controller'];self.assertEqual(d['controls'],m['sample_count'])
                        self.assertLessEqual(d['stall_starts'],r.C['stall_attempts'])
                        self.assertLessEqual(d['stall_controls'],r.C['stall_attempts']*r.C['stall_duration'])
                        if x['second_success']:self.assertTrue(m['rear_clear'])
                        if a=='terminal':self.assertEqual(d['stall_controls']+d['margin_controls']+d['slowed_controls'],0)
                if a in r.ARMS[2:]:
                    for x,y in zip(z,rows['v32_lower']):
                        for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback'):
                            self.assertEqual(x[k],y[k])
        self.assertFalse(any(j['gate'].values()))
        self.assertFalse(any(j['scoped_second_gate'].values()))
        # Actual recovery commands completed on three timeout cases, not
        # physical strip release or full-course success.
        z=r.read_rows(root,'test','recovery')
        active=[x for x in z if x['second_controller']['recover_starts']]
        self.assertEqual([x['seed'] for x in active],[37402,37460,37462])
        self.assertEqual(sum(x['second_controller']['recover_reverse_controls'] for x in active),120)
        self.assertEqual(sum(x['second_controller']['recover_retry_controls'] for x in active),180)
        self.assertTrue(all(x['status']=='SECOND_TIMEOUT' and x['second_measure']['phase_at_stop']==0 for x in active))
        self.assertTrue(all(not x['second_controller']['recover_starts'] for x in z if x['success']))
if __name__=='__main__':unittest.main()
