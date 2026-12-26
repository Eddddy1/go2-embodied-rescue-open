# SPDX-License-Identifier: Apache-2.0
import unittest,json
from training_public import terrain_prepare_recovery_v43 as r
class PrepareRecovery(unittest.TestCase):
    def test_disjoint(self):
        subsets=[set(sum(x.values(),[])) for x in r.FRESH.values()]
        subsets.append({n for n,_ in r.DIAGNOSTIC})
        self.assertEqual(len(set.union(*subsets)),sum(map(len,subsets)))
        self.assertGreater(r.CONFIG['margin_reserve'],r.v40.C['min_margin'])
    def test_archive(self):
        path=r.ROOT/'evidence/prepare_recovery_v43'
        report=json.loads((path/'summary.json').read_text())
        self.assertFalse(report['promoted'])
        self.assertEqual(report['diagnostic']['exact_replay'],len(r.DIAGNOSTIC))
        self.assertEqual(report['diagnostic']['audit'],r.audit(r.read(path,'diagnostic','v40')))
        selected=report['selected']
        for split in r.FRESH:
            arms=('old_reverse',*r.MODES) if split=='train' else ('old_reverse','v40',selected)
            rows={a:r.read(path,split,a) for a in arms}
            common=[all(z[i]['numeric_valid'] for z in rows.values()) for i in range(len(rows['old_reverse']))]
            self.assertEqual(report['split'][split]['common_n'],sum(common))
            for a,z in rows.items():
                self.assertTrue(r.v30.match_setup(z,rows['old_reverse']))
                self.assertTrue(all(all(x[k]==y[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback')) for x,y in zip(z,rows['old_reverse'])))
                self.assertEqual(r.v40.metrics(z),report['split'][split]['all'][a])
                self.assertEqual(r.v40.metrics([x for x,ok in zip(z,common) if ok]),report['split'][split]['common'][a])
                for q in r.audit(z):
                    self.assertLessEqual(q['ready_controls'],q['controls'])
                    if q['entered_lift']:self.assertGreaterEqual(q['ready_controls'],r.v40.C['prepare_support_dwell'])
        gate=all(r.v40.gate(report['split'][s][q][selected],report['split'][s][q][a])
            for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40'))
        self.assertEqual(gate,report['gate'])
if __name__=='__main__':unittest.main()
