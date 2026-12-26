# SPDX-License-Identifier: Apache-2.0
import unittest,json,hashlib
import numpy as np
from training_public import terrain_contact_release_v40 as r
class ContactReleaseTests(unittest.TestCase):
    def test_seeds_and_triangle(self):
        a=[set(sum(q.values(),[])) for q in r.SEEDS.values()]
        self.assertEqual([len(z) for z in a],[12,12,24]);self.assertEqual(len(set.union(*a)),sum(map(len,a)))
        np.testing.assert_allclose(r.barycentric([.25,.25],[[0,0],[1,0],[0,1]]),[.5,.25,.25])
        self.assertLess(min(r.barycentric([1,1],[[0,0],[1,0],[0,1]])),0)
    def test_archive_exact_prefix_phase_and_targets(self):
        root=r.ROOT/'evidence/contact_release_v40';j=json.loads((root/'summary.json').read_text())
        self.assertFalse(j['promoted']);self.assertEqual(j['selection']['selected'],0)
        for split in r.SEEDS:
            arms=(r.ARM_OLD,'contact0','contact1') if split=='train' else ('baseline',r.ARM_OLD,'contact_selected')
            rr={a:r.read(root,split,a) for a in arms};old=rr[r.ARM_OLD];common=[all(z[i]['numeric_valid'] for z in rr.values()) for i in range(len(old))]
            self.assertEqual(sum(common),j['split'][split]['common_n'])
            for a,z in rr.items():
                self.assertTrue(r.v30.match_setup(z,old))
                self.assertEqual(r.metrics(z),j['split'][split]['all'][a])
                self.assertEqual(r.metrics([x for x,ok in zip(z,common) if ok]),j['split'][split]['common'][a])
                if a!='baseline':
                    self.assertTrue(all(all(x[k]==y[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback')) for x,y in zip(z,old)))
                for x in z:
                    f=(x.get('second_controller') or {}).get('foot_skill')
                    if not f or not f['attempted']:continue
                    o=f['onset'];self.assertEqual(r.sha(np.asarray(o['integration'],np.float64)),o['integration_sha256'])
                    self.assertEqual(len(f['trace']),f['total'])
                    self.assertGreaterEqual(len(f['commands']),f['total']);self.assertLessEqual(len(f['commands']),f['total']+1)
                    for c in f['commands']:self.assertTrue(len(c['target'])==12 and np.isfinite(c['target']).all() and 1<=c['native_substeps']<=10)
                    self.assertGreaterEqual(o['substeps'],x['first_substeps'])
                    if f['status']=='STRICT_STEP_SUCCESS':
                        self.assertTrue(f['unloaded']);self.assertTrue(f['reached']);self.assertGreaterEqual(f['dwell'],10)
                        self.assertGreaterEqual(f['max_lift_m'],r.C['min_lift_m'])
                        self.assertGreaterEqual(f['max_reach_m'],r.C['min_reach_m'])
    def test_actual_train_step_not_claimed_course_completion(self):
        p=r.ROOT/'evidence/contact_release_v40'
        x=next(x for x in r.read(p,'train','contact0') if x['seed']==40000)
        f=x['second_controller']['foot_skill']
        self.assertEqual(f['status'],'STRICT_STEP_SUCCESS')
        self.assertEqual(f['min_other_after_unload'],3)
        self.assertEqual(f['dwell'],10);self.assertEqual(f['total'],114)
        self.assertEqual(x['status'],'SECOND_TIMEOUT')
if __name__=='__main__':unittest.main()
