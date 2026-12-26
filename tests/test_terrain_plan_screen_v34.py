# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
import numpy as np
from training_public import terrain_plan_screen_v34 as v

class PlanScreenTests(unittest.TestCase):
    def test_plans_only_two_past_targets_and_bounds(self):
        prev=np.zeros((2,12));prev[1]=.03
        lo=np.full(12,-.3);hi=np.full(12,.09)
        requested,applied=v.plans(prev,lo,hi)
        self.assertEqual(requested.shape,(9,8,12))
        np.testing.assert_array_equal(applied,np.clip(requested,lo,hi))
        for leg in range(4):
            a=1+2*leg
            np.testing.assert_allclose(requested[a+1,:,3*leg+1]-requested[a,:,3*leg+1],.16*np.minimum(np.arange(1,9)/2,1))
        self.assertTrue(np.all(np.abs(requested[0]-prev[-1])<=.100000001))
    def test_disjoint_seeds_and_ordered_risk(self):
        a=set(sum(v.SEEDS['dev'].values(),[]));b=set(sum(v.SEEDS['test'].values(),[]))
        self.assertEqual((len(a),len(b)),(12,12));self.assertFalse(a&b)
        old=set(sum(v.v31.SEEDS.values(),[]));self.assertFalse((a|b)&old)
        s=np.zeros((2,9,63));s[:,:,2]=.30;s[:,:,41]=1.;s[:,:,37:41]=[-.3,.3,-.2,.2]
        s[1,:,39]=-.81
        risk,utility=v.rank_values(s)
        self.assertGreater(risk[1],risk[0]);self.assertLess(utility[1],utility[0])
    def test_actual_archive_and_ranking(self):
        root=v.ROOT/'evidence/plan_screen_v34';j=json.loads((root/'summary.json').read_text())
        for split in v.SEEDS:
            p=root/split;courses=json.loads(lzma.decompress((p/'courses.json.xz').read_bytes()));groups=v.unpack(p)
            self.assertEqual(v.counts(courses,groups),j['split'][split]['native'])
            self.assertEqual({r['seed'] for r in courses},set(sum(v.SEEDS[split].values(),[])))
            for g in groups:
                req,a=v.plans(g['previous'],g['lo'],g['hi'])
                np.testing.assert_array_equal(req,g['requested']);np.testing.assert_array_equal(a,g['action'])
                for q in g['branches']:
                    np.testing.assert_array_equal(q['state'][0],g['branches'][0]['state'][0])
                    self.assertEqual(len(q['state']),len(q['elapsed'])+1)
                    self.assertLessEqual(int(q['elapsed'].sum()),80)
            rr=json.loads(lzma.decompress((p/'ranks.json.xz').read_bytes()))
            for k,z in rr.items():
                self.assertEqual(v.aggregate(z),j['split'][split]['ranking'][k]['all'])
                for d in v.SEEDS[split]:
                    self.assertEqual(v.aggregate([x for x in z if x['domain']==d]),j['split'][split]['ranking'][k]['domains'][d])
        self.assertFalse(j['route_promotion'])

if __name__=='__main__':unittest.main()
