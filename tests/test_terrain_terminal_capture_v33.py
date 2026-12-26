# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
from training_public import terrain_terminal_capture_v33 as r
class TerminalCaptureTests(unittest.TestCase):
    def test_disjoint_groups_and_geometry(self):
        a={x for ss in r.DEV.values() for x in ss};b={x for ss in r.SEEDS['validation'].values() for x in ss};c={x for ss in r.SEEDS['test'].values() for x in ss}
        self.assertEqual((len(a),len(b),len(c)),(10,10,20));self.assertTrue(a.isdisjoint(b|c) and b.isdisjoint(c));self.assertGreater(r.C['capture_target_x'],r.v14.TARGET1);self.assertTrue(all({x%2 for x in ss}=={0,1} for by in (r.DEV,*r.SEEDS.values()) for ss in by.values()))
    def test_native_receipts_and_budgets(self):
        out=r.ROOT/'evidence/terminal_capture_v33';report=json.loads((out/'summary.json').read_text());self.assertFalse(report['promoted'])
        for s in r.SEEDS:
            b={a:json.loads(lzma.decompress((out/f'{s}_{a}.json.xz').read_bytes())) for a in r.ARMS};self.assertTrue(all(r.v30.match_setup(b['baseline'],b[a]) for a in r.ARMS[1:]))
            for a in r.ARMS:
                for x in b[a]:
                    self.assertEqual(sum(x['first_measure']['phase_controls'].values()),x['first_measure']['sample_count']);self.assertLessEqual(x['first_measure']['sample_count'],600)
                    if a in r.ARMS[2:]:
                        d=x['capture_controller'];self.assertLessEqual(d['approach_controls'],220);self.assertLessEqual(d['traverse_controls'],380);self.assertLessEqual(d['capture_controls'],d['traverse_controls'])
                        if d['capture_started']:self.assertGreaterEqual(d['capture_start_x'],r.C['capture_trigger_x']);self.assertGreaterEqual(d['capture_start_margin'],-1e-10)
                    if x['success']:self.assertGreaterEqual(x['goal_stable_controls'],15)
    def test_development_observed_receipts(self):
        out=r.ROOT/'evidence/terminal_capture_v33'
        for a in r.ARMS:
            z=json.loads(lzma.decompress((out/f'dev_{a}.json.xz').read_bytes()));self.assertEqual(len(z),10)
            for x in z:
                d=x['first_measure'];self.assertEqual(len(d['trace']),d['sample_count']);self.assertTrue(all(len(t)==len(r.OBS_FIELDS) for t in d['trace']))
if __name__=='__main__':unittest.main()
