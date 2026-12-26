# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
from training_public import terrain_first_gap_v30 as r
class FirstGapTests(unittest.TestCase):
    def test_disjoint_geometry_and_budget(self):
        dev={n for ss in r.DEV.values() for n in ss};val={n for ss in r.SEEDS['validation'].values() for n in ss};test={n for ss in r.SEEDS['test'].values() for n in ss}
        self.assertTrue(dev.isdisjoint(val|test) and val.isdisjoint(test));self.assertEqual((len(dev),len(val),len(test)),(10,10,20));self.assertAlmostEqual(r.LANE[1]-r.LANE[0],.66);self.assertEqual(r.APPROACH+r.TRAVERSE,600)
    def test_paired_native_receipts(self):
        out=r.ROOT/'evidence/first_gap_v30';summary=json.loads((out/'summary.json').read_text());self.assertFalse(summary['promoted'])
        for s in r.SEEDS:
            rr={a:json.loads(lzma.decompress((out/f'{s}_{a}.json.xz').read_bytes())) for a in r.ARMS};self.assertTrue(all(r.match_setup(rr['baseline'],rr[a]) for a in r.ARMS[1:]));self.assertTrue(r.v21.matched(rr['baseline'],rr['v27_lower']))
            for a in r.ARMS[2:]:
                for x in rr[a]:
                    d=x['first_feedback'];self.assertLessEqual(d['approach_controls'],r.APPROACH);self.assertLessEqual(d['traverse_controls'],r.TRAVERSE);self.assertLessEqual(d['reacquire_controls'],d['traverse_controls']);self.assertEqual(x['native_substeps'],x['first_substeps']+x.get('cross_substeps',0)+x['second_substeps']+x['goal_return_substeps'])
                    if x['first_status']=='SUCCESS':self.assertTrue(d['first_rear_clear'] and d['entry_accepted'])
                    if x['success']:self.assertGreaterEqual(x['goal_stable_controls'],15)
if __name__=='__main__':unittest.main()
