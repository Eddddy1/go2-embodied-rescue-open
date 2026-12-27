# SPDX-License-Identifier: Apache-2.0
import unittest,json,lzma
from training_public import terrain_geometry_factorial_v112 as t

class FactorialTests(unittest.TestCase):
    def compare(self,a,b):
        if isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for k in a:self.compare(a[k],b[k])
        elif isinstance(a,list):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.compare(x,y)
        elif isinstance(a,float):self.assertAlmostEqual(a,b,places=10)
        else:self.assertEqual(a,b)
    def test_archive(self):
        root=t.t.ROOT/'evidence/geometry_factorial_v112';allrows={}
        for stage,n in [('v112',32),('v113',48),('v114',64)]:
            rows=[r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];allrows[stage]=rows
            self.assertEqual(len(rows),n);self.compare(t.summarize(rows),json.loads((root/f'{stage}_summary.json').read_text()))
            for r in rows:
                f=r['setup']['factorial'];self.assertEqual(f['initial_integration_sha256'],f['after_integration_sha256'])
                off=sorted((f['box_ids'] if r['arm'] in ('strips_only','flat') else [])+(f['strip_ids'] if r['arm'] in ('boxes_only','flat') else []))
                self.assertEqual(f['disabled_ids'],off);self.assertFalse(any(x['hit'] in off for x in f['center_rays_after']))
                for i,p,q in zip(f['box_ids']+f['strip_ids'],f['original_pos'],f['final_pos']):
                    self.assertEqual(p[:2],q[:2]);self.assertEqual(q[2],-2. if i in off else p[2])
                self.compare(r['factorial_observation'],t.observer_summary(r))
        self.assertFalse({r['seed'] for r in allrows['v112']}&{r['seed'] for r in allrows['v113']+allrows['v114']});self.assertFalse({r['seed'] for r in allrows['v113']}&{r['seed'] for r in allrows['v114']})
        from training_public import terrain_geometry_audit_v114 as audit, terrain_geometry_observability_v114 as vis
        self.compare({k:audit.audit(rows) for k,rows in allrows.items()},json.loads((root/'v114_matched_audit.json').read_text()))
        v=json.loads((root/'v114_visibility.json').read_text());self.assertEqual(vis.summarize(v['rows']),v['summary']);self.assertEqual(v['summary']['fixtures'],32);self.assertEqual(v['summary']['explicit_box_center_rays'],128);self.assertEqual(v['summary']['physical_steps'],0)
        self.assertFalse(json.loads((root/'decision.json').read_text())['promoted'])
    def test_original_native_parity(self):
        cache=t.t.ensure_assets(t.t.ROOT/'.asset_cache');ref=t.t.fetch_reference(cache/'rough_reference_v04')
        a=t.v37.worker((cache,ref,114000,'nominal','recovery'),first_arm='v32_lower',detail=True)
        b=t.worker((cache,ref,114000,'nominal','original','test'))
        for k in ('arm','split','factorial_observation'):a.pop(k,None);b.pop(k,None)
        b['setup'].pop('factorial');b['first_measure'].pop('trace')
        self.assertEqual(a,b)
    def test_factorial_sign(self):
        q={(1,'nominal'):{a:{'numeric_valid':True,'first_status':'SUCCESS' if a in ('strips_only','flat') else 'CONTACT'} for a in t.ARMS}}
        s=t.contrasts(q,'first')['all']['all'];self.assertEqual(s['remove_boxes_strips_present']['mean'],1.);self.assertEqual(s['remove_strips_boxes_present']['mean'],0.);self.assertEqual(s['interaction']['mean'],0.)
if __name__=='__main__':unittest.main()
