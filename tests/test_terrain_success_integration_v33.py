# SPDX-License-Identifier: Apache-2.0
"""Supplemental v33 receipt and unchanged model integration checks."""
import unittest,json,lzma,hashlib
from training_public import terrain_success_integration_v33 as s
from training_public import terrain_terminal_capture_v33 as r

class SuccessIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.out=r.ROOT/'evidence/terminal_capture_v33'
    def read(self,split,arm):
        return json.loads(lzma.decompress((self.out/f'{split}_{arm}.json.xz').read_bytes()))
    def test_frozen_actor_and_matched_supplement(self):
        meta=json.loads((self.out/'model_sha.json').read_text())
        self.assertEqual(meta['checkpoint_sha256'],'6e2cd25481c4b3715308a9ee01e63cb3b82bd8d7db2505734dc1e0f6cce6dd79')
        self.assertEqual(hashlib.sha256(s.WEIGHT.read_bytes()).hexdigest(),meta['checkpoint_sha256'])
        self.assertEqual(meta['arm'],s.ARM)
        for split,n in (('validation',10),('test',20)):
            z=self.read(split,s.ARM)
            self.assertEqual(len(z),n)
            self.assertTrue(all(r.v30.match_setup(self.read(split,a),z) for a in r.ARMS))
            self.assertEqual({row['seed'] for row in z},{n for ss in r.SEEDS[split].values() for n in ss})
            for row in z:
                self.assertTrue(row['numeric_valid'])
                self.assertEqual(row['arm'],s.ARM)
                self.assertIsNone(row['capture_controller'])
                d=row['first_feedback'];m=row['first_measure']
                self.assertLessEqual(d['learned_controls'],d['guard_controls'])
                self.assertLessEqual(d['guard_controls'],d['traverse_controls'])
                self.assertEqual(m['sample_count'],d['approach_controls']+d['traverse_controls'])
                self.assertEqual(m['sample_count'],sum(m['phase_controls'].values()))
            for b in r.ARMS[:2]:
                self.assertFalse(r.v30.gate(r.metrics(z),r.metrics(self.read(split,b))))
    def test_counts_and_budgets(self):
        counts={}
        for split,expected_n in (('dev',40),('validation',50),('test',100)):
            arms=r.ARMS if split=='dev' else r.ARMS+(s.ARM,)
            z=[x for arm in arms for x in self.read(split,arm)]
            counts[split]=(len(z),sum(x['native_substeps'] for x in z))
            self.assertEqual(len(z),expected_n)
            self.assertTrue(all(x['numeric_valid'] for x in z))
        self.assertEqual(counts,{'dev':(40,165787),'validation':(50,287859),'test':(100,542004)})
        for split,expected in (('validation',(4,0,3,3,1,477)),('test',(10,3,1,12,0,925))):
            z=self.read(split,s.ARM);m=r.metrics(z)['all']
            result=tuple(m[k] for k in ('first_pass','goal_success','contacts','exits','falls'))+(sum(x['first_feedback']['learned_controls'] for x in z),)
            self.assertEqual(result,expected)
        base=r.metrics(self.read('test','baseline'))['all']
        self.assertEqual(base['first_failure_phase'],{'0':0,'1':12,'2':1})
    def test_actual_selected_successes_and_replay_receipts(self):
        z=self.read('test',s.ARM)
        wins={x['seed']:x for x in z if x['success']}
        self.assertEqual({n:x['first_feedback']['learned_controls'] for n,x in wins.items()},{33440:50,33461:81,33480:28})
        for n,x in wins.items():
            self.assertEqual(x['status'],'SUCCESS')
            self.assertEqual(x['first_status'],'SUCCESS')
            self.assertTrue(x['second_success'])
            self.assertGreaterEqual(x['goal_stable_controls'],15)
            self.assertLessEqual(x['peak_body_edge_m'],.8)
            self.assertEqual(x['peak_obstacle_force_N'],0.)
        for n,name in ((33440,'mass'),(33480,'combined')):
            p=r.ROOT/f'assets/terrain_success_selector_{name}_v33.json'
            m=json.loads(p.read_text());x=wins[n]
            self.assertTrue(m['exact_native_receipt']);self.assertEqual(m['seed'],n)
            for k in ('domain','arm','status','first_status','native_substeps','final_xy','goal_stable_controls'):
                self.assertEqual(m[k],x[k])
            for k,l in (('goal_distance_m','goal_distance'),('peak_obstacle_N','peak_obstacle_force_N'),('peak_edge_m','peak_body_edge_m')):
                self.assertEqual(m[k],x[l])
            self.assertEqual(m['learned_controls'],x['first_feedback']['learned_controls'])
            self.assertGreater(p.with_suffix('.mp4').stat().st_size,0)

if __name__=='__main__':unittest.main()
