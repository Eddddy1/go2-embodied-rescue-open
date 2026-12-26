# SPDX-License-Identifier: Apache-2.0
import hashlib,json,unittest
import numpy as np
from training_public import terrain_low_friction_reserve_v36 as r
from training_public import terrain_slip_integration_v36 as learned

class ReserveTests(unittest.TestCase):
    def setUp(self):
        self.out=r.ROOT/'evidence/low_friction_reserve_v36'
    def rows(self,split,arm):return r.read_rows(self.out,split,arm)
    def test_disjoint_seed_and_geometric_bounds(self):
        seeds=[{n for a in x.values() for n in a} for x in (r.DEV,*r.SEEDS.values())]
        self.assertEqual([len(x) for x in seeds],[16,14,28])
        self.assertEqual(len(set.union(*seeds)),sum(map(len,seeds)))
        self.assertEqual([len(x['low_friction']) for x in (r.DEV,*r.SEEDS.values())],[8,6,12])
        lo=np.array([0.,-.67,0.]);hi=np.array([1.,-.30,1.]);t=r.reserve_target(lo,hi,.06);half=(hi[1]-lo[1])/2
        self.assertGreaterEqual(t,r.v30.LANE[0]+half+r.C['outer_reserve_m'])
        self.assertLessEqual(t,r.v30.LANE[1]-half-r.C['inner_reserve_m'])
        self.assertEqual(r.reserve_target(np.array([0.,-.8,0.]),np.array([1.,.8,1.]),.06),r.v30.CENTER)
    def test_preserved_development_pilot_and_revised_traces(self):
        for split in ('pilot','dev'):
            b=self.rows(split,'baseline');self.assertEqual(len(b),16)
            for arm in r.ARMS:
                z=self.rows(split,arm)
                self.assertTrue(r.v30.match_setup(b,z))
                for x in z:
                    m=x['first_measure'];self.assertEqual(len(m['trace']),m['sample_count'])
                    self.assertEqual(sum(m['phase_controls'].values()),m['sample_count'])
                    self.assertTrue(all(len(t)==len(r.v33.OBS_FIELDS) for t in m['trace']))
            self.assertEqual(sum(x['status']=='SUCCESS' for x in b),7)
        for a in r.ARMS[:2]:
            self.assertEqual(self.rows('pilot',a),self.rows('dev',a))
        self.assertEqual([sum(x['status']=='SUCCESS' for x in self.rows('pilot',a)) for a in r.ARMS],[7,9,5,6])
        self.assertEqual([sum(x['status']=='SUCCESS' for x in self.rows('dev',a)) for a in r.ARMS],[7,9,9,10])
    def test_locked_main_and_supplemental_receipts(self):
        j=json.loads((self.out/'summary.json').read_text())
        self.assertFalse(j['promoted'])
        self.assertEqual(hashlib.sha256(r.WEIGHT.read_bytes()).hexdigest(),j['actor_sha256'])
        h=json.loads((self.out/'v35_model_sha.json').read_text())
        self.assertEqual(hashlib.sha256(learned.WEIGHT.read_bytes()).hexdigest(),h['checkpoint_sha256'])
        self.assertEqual(h['checkpoint_sha256'],learned.FROZEN_SHA)
        for split,n in (('validation',14),('test',28)):
            rows={a:self.rows(split,a) for a in r.ARMS+(learned.ARM,)}
            base=rows['baseline'];self.assertTrue(all(r.v30.match_setup(base,z) for z in rows.values()))
            self.assertEqual(len(base),n)
            common=[all(rows[a][i]['numeric_valid'] for a in r.ARMS) for i in range(n)]
            self.assertEqual(sum(common),j['split'][split]['common_n'])
            for arm in r.ARMS:
                z=rows[arm]
                self.assertEqual(r.metrics(z),j['split'][split]['all'][arm])
                self.assertEqual(r.metrics([x for i,x in enumerate(z) if common[i]]),j['split'][split]['common'][arm])
                for x in z:
                    m=x['first_measure'];self.assertEqual(sum(m['phase_controls'].values()),m['sample_count']);self.assertLessEqual(m['sample_count'],600)
                    if arm in r.ARMS[2:]:
                        d=x['reserve_controller'];self.assertLessEqual(d['reserve_controls'],d['traverse_controls']);self.assertLessEqual(d['slowed_controls'],d['traverse_controls'])
                        if arm=='inward_reserve':self.assertEqual(d['slowed_controls'],0)
            z=rows[learned.ARM];allcommon=[all(rows[a][i]['numeric_valid'] for a in rows) for i in range(n)]
            for b in r.ARMS[:2]:
                self.assertFalse(r.v30.gate(r.metrics(z),r.metrics(rows[b])))
                self.assertFalse(r.v30.gate(r.metrics([x for i,x in enumerate(z) if allcommon[i]]),r.metrics([x for i,x in enumerate(rows[b]) if allcommon[i]])))
            for x in z:
                d=x['slip_profile'];self.assertLessEqual(d['active_controls'],d['sample_count']);self.assertIn(d['profile'],(0,1,2))
                if d['profile']==0:self.assertEqual(d['active_controls'],0)
                self.assertEqual(d['sample_count'],x['first_measure']['sample_count'])
        self.assertFalse(any(j['gate'].values()))
    def test_learned_actual_activation_not_credit_fallback(self):
        a=self.rows('validation',learned.ARM);b=self.rows('test',learned.ARM)
        self.assertEqual(sum(x['slip_profile']['active_controls'] for x in a),477)
        self.assertEqual(sum(x['slip_profile']['active_controls'] for x in b),2341)
        self.assertEqual([x['seed'] for x in a if x['success'] and x['slip_profile']['active_controls']>0],[36223])
        self.assertEqual([x['seed'] for x in b if x['success']],[36460])
        self.assertEqual([x['seed'] for x in b if x['success'] and x['slip_profile']['active_controls']>0],[])

if __name__=='__main__':unittest.main()
