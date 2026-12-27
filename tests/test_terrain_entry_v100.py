# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
import numpy as np
from training_public import terrain_entry_v100 as t
class EntryTests(unittest.TestCase):
    def test_hull_margin_and_degenerate(self):
        p=[[-1,-1],[1,-1],[1,1],[-1,1]]
        self.assertAlmostEqual(t.hull_margin(p,[0,0]),1.)
        self.assertAlmostEqual(t.hull_margin(p,[1.5,0]),-.5)
        self.assertIsNone(t.hull_margin(p[:2],[0,0]));self.assertIsNone(t.hull_margin([[0,0],[1,1],[2,2]],[0,0]))
    def test_prediction_and_bounded_command(self):
        lo=np.array([.7,-.77]);hi=np.array([1.1,-.18]);cmd=np.array([.4,0.,0.]);p=t.prediction(lo,hi,-.15,.4)
        self.assertLess(p[0],lo[1]);self.assertLess(p[1],hi[1])
        np.testing.assert_equal(t.correction(cmd,0,lo,hi,-.15,.4,False),cmd)
        c=t.correction(cmd,0,lo,hi,-.15,.4,True);self.assertAlmostEqual(c[0],cmd[0]);self.assertLessEqual(abs(c[1]-cmd[1]),t.C['lateral_cap']+1e-9);self.assertLessEqual(abs(c[2]-cmd[2]),t.C['yaw_rate_cap']+1e-9)
    def test_frozen_parity(self):
        cache=t.ensure_assets(t.ROOT/'.asset_cache');ref=t.fetch_reference(cache/'rough_reference_v04');seed=102000
        a=t.v37.worker((cache,ref,seed,'nominal','recovery'),first_arm='v32_lower');b=t.entry((cache,ref,seed,'nominal','frozen','test'))
        for k in ('arm','entry','split','first_arm'):a.pop(k,None);b.pop(k,None)
        self.assertEqual(a,b)
    def test_archives(self):
        root=t.ROOT/'evidence/entry_v100';all_rows={}
        for stage,count in [('v100',50),('v101',48),('v102',64)]:
            rows=[r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];self.assertEqual(len(rows),count);all_rows[stage]=rows;self.assertEqual(t.summarize(rows),json.loads((root/f'{stage}_summary.json').read_text()))
            for r in rows:
                for x in r.get('entry',{}).get('trace',[]):
                    self.assertEqual(len(x),len(t.TRACE))
                    if x[15]:self.assertLessEqual(abs(x[21]-x[18]),t.C['yaw_rate_cap']+1e-9)
                    if r['arm']=='frozen':self.assertFalse(x[15])
        from training_public.terrain_entry_audit_v102 import summarize as stage_audit
        self.assertEqual(stage_audit(all_rows['v102']),json.loads((root/'v102_stage_audit.json').read_text()))
        flat=json.loads((root/'flat_selection.json').read_text())['selected'];self.assertEqual(flat,t.choose([r for r in all_rows['v100'] if r['split']=='dev'],t.FLAT_ARMS))
        sel=json.loads((root/'entry_selection.json').read_text())['selected'];self.assertEqual(sel,t.choose(all_rows['v101'],t.ENTRY_ARMS));self.assertEqual(t.decision(all_rows['v102'],sel),json.loads((root/'v102_decision.json').read_text()))
if __name__=='__main__':unittest.main()
