# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
import numpy as np
from training_public import terrain_plan_screen_boundary_v34 as v

class BoundaryScreenTests(unittest.TestCase):
    def test_locked_seed_and_actual_plan_schema(self):
        primary=set(sum([sum(s.values(),[]) for s in v.p.SEEDS.values()],[]))
        self.assertFalse(primary&set(sum(v.SEEDS.values(),[])))
        prev=np.zeros((2,12));req,t=v.plans(prev,-np.ones(12),np.ones(12))
        self.assertEqual(req.shape,(9,8,12));np.testing.assert_array_equal(req,t)
        self.assertAlmostEqual(np.max(np.abs(req)),.12)
    def test_lossless_native_mixed_group_and_metric_receipts(self):
        root=v.ROOT/'evidence/plan_screen_boundary_v34';p=root/'boundary'
        j=json.loads((root/'summary.json').read_text());groups=v.p.unpack(p)
        courses=json.loads(lzma.decompress((p/'courses.json.xz').read_bytes()))
        self.assertEqual(v.p.counts(courses,groups),j['native'])
        self.assertEqual({x['seed'] for x in courses},set(sum(v.SEEDS.values(),[])))
        self.assertEqual([x['seed'] for x in courses if not x['numeric_valid']],[34701])
        self.assertFalse(any(x['seed']==34701 for x in groups))
        for g in groups:
            a,b=v.plans(g['previous'],g['lo'],g['hi'])
            np.testing.assert_array_equal(a,g['requested']);np.testing.assert_array_equal(b,g['action'])
            for q in g['branches']:
                np.testing.assert_array_equal(q['state'][0],g['branches'][0]['state'][0])
        rows=json.loads(lzma.decompress((p/'ranks.json.xz').read_bytes()))
        for m,q in rows.items():
            self.assertEqual(v.p.aggregate(q),j['ranking'][m]['all'])
            self.assertEqual(v.mixed_metrics(q),j['ranking'][m]['mixed_risk'])
            mixed=[r for r in q if any(r['safe']) and not all(r['safe'])]
            self.assertEqual(len(mixed),1)
            z=mixed[0]
            self.assertEqual((z['seed'],z['control']),(34741,368))
            self.assertEqual(z['safe'],[False]*8+[True])
            self.assertFalse(z['safe'][z['choice']])
        self.assertFalse(j['route_promotion'])
if __name__=='__main__':unittest.main()
