# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
import numpy as np
from training_public import terrain_overlap_v103 as t

class OverlapTests(unittest.TestCase):
    def test_scope(self):
        z=[0.]*len(t.FIELDS);z[t.F['lo_x']]=t.v30.FACE_X-.2;z[t.F['hi_x']]=t.v30.FACE_X+.1;z[t.F['cmd_x']]=.4
        self.assertTrue(t.eligible(z))
        c=np.array([.4,.05,0.]);np.testing.assert_array_equal(t.correction(c,z,None),c)
        z[t.F['lo_x']]=t.v30.FACE_REAR+.01
        self.assertFalse(t.eligible(z))
        np.testing.assert_array_equal(t.correction(c,z,{}),c)
    def test_predict_and_gate(self):
        z=[0.]*len(t.FIELDS);z[t.F['lo_x']]=t.v30.FACE_X-.2;z[t.F['hi_x']]=t.v30.FACE_X+.1
        for k,v in dict(cmd_x=.4,cmd_y=.08,vy=-.1,outer=.02,inner=.1,loaded=3,up=1.).items():z[t.F[k]]=v
        m=dict(features=['vy'],mean=[0.],scale=[1.],coef=[[-.03,.03],[0.,0.]])
        c=np.array([.4,.08,0.]);p=t.correction(c,z,m);self.assertAlmostEqual(p[0],c[0]);self.assertGreater(p[1],c[1]);self.assertLessEqual(p[1]-c[1],t.C['max_lateral_delta']+1e-10);self.assertAlmostEqual(p[2],c[2])
        z[t.F['loaded']]=1;np.testing.assert_array_equal(t.correction(c,z,m),c)
    def test_native_frozen_parity(self):
        cache=t.t.ensure_assets(t.t.ROOT/'.asset_cache');ref=t.t.fetch_reference(cache/'rough_reference_v04')
        a=t.v37.worker((cache,ref,105000,'nominal','recovery'))
        b=t.worker((cache,ref,105000,'nominal','frozen','test',None))
        for k in ('arm','entry','split','first_arm'):a.pop(k,None);b.pop(k,None)
        self.assertEqual(a,b)

    def test_archives(self):
        root=t.t.ROOT/'evidence/overlap_v103'
        def rows(stage):
            return [r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))]
        fit,val,test=[rows(x) for x in ('v103','v104','v105')]
        self.assertEqual(len(fit),24);self.assertEqual(len(val),16);self.assertEqual(len(test),32 if all(r['arm']=='frozen' for r in test) else 64)
        self.assertFalse({r['seed'] for r in fit}&{r['seed'] for r in val+test});self.assertFalse({r['seed'] for r in val}&{r['seed'] for r in test})
        models=json.loads((root/'predictors.json').read_text())
        for name,names in [('state',t.STATE_FEATURES),('full',t.FEATURES)]:
            m=t.fit(fit,names);self.assertEqual(m['samples'],models[name]['samples']);np.testing.assert_allclose(m['coef'],models[name]['coef'],rtol=1e-7,atol=1e-9)
        for stage,rr in [('v103',fit),('v104',val),('v105',test)]:
            s=json.loads((root/f'{stage}_summary.json').read_text());self.assertEqual(s['steps'],sum(r['native_substeps'] for r in rr));self.assertEqual(s['valid'],sum(r['numeric_valid'] for r in rr));self.assertEqual(s['diagnosis'],t.diagnosis(rr))
            for r in rr:
                for z in r['entry']['trace']:
                    self.assertEqual(len(z),len(t.FIELDS))
                    if z[-1]:self.assertEqual(r['arm'],'predictive');self.assertTrue(t.eligible(z))
        for stage,rr in [('v104',val),('v105',test)]:
            s=json.loads((root/(f'{stage}_validation.json' if stage=='v104' else f'{stage}_test.json')).read_text())
            new=t.metrics(rr,models)
            for domain,by in new.items():
                for name,m in by.items():
                    self.assertAlmostEqual(m['scene_balanced_mae_m'],s['metrics'][domain][name]['scene_balanced_mae_m'],places=10)
                    for k in ('risk_tp','risk_fp','risk_n','samples','scenes'):self.assertEqual(m[k],s['metrics'][domain][name][k])
        q=t.qualify(t.metrics(val,models));self.assertEqual(q,json.loads((root/'v104_validation.json').read_text())['qualified'])
        report=json.loads((root/'v105_test.json').read_text());self.assertEqual(q,report['candidate_admitted']);self.assertFalse(report['promoted'])
        self.assertEqual(report['decision'],t.t.decision(test,'predictive') if q else None)
        from training_public import terrain_overlap_calibration_v105 as cal
        lock=json.loads((root/'calibration_lock.json').read_text());self.assertTrue(cal.lock_matches(cal.calibrate(val,models['state']),lock));self.assertFalse(cal.lock_matches({**lock,'threshold_m':lock['threshold_m']+1e-6},lock))
        c=json.loads((root/'v105_calibration.json').read_text())
        self.assertEqual(cal.report(val,models['state'],lock['threshold_m']),c['validation'])
        self.assertEqual(cal.report(test,models['state'],lock['threshold_m']),c['test'])

if __name__=='__main__':unittest.main()
