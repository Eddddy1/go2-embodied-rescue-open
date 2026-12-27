# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_register_v88 as r
class RegisterTests(unittest.TestCase):
    def test_box_registration(self):
        # Exact analytic rectangular room, independent unit check only.
        x=np.cos(r.old.ANG);y=np.sin(r.old.ANG);origin=r.old.CFG['sensor_origin_forward_m']
        dx=np.where(x>0,1.8-origin,-1.5-origin)/np.where(abs(x)>1e-9,x,np.nan)
        dy=np.where(y>0,1.3,-1.4)/np.where(abs(y)>1e-9,y,np.nan)
        scan=np.fmin(dx,dy)
        ref=r.segments(scan,np.zeros(2),0.)
        pos=np.array([.045,-.03]);yaw=.02
        delta,rec=r.register(scan,pos,yaw,ref)
        self.assertEqual(rec['reason'],'accepted');self.assertLess(rec['rms_after'],rec['rms_before'])
        self.assertLess(np.linalg.norm(pos+delta[:2]),np.linalg.norm(pos));self.assertLess(abs(yaw+delta[2]),abs(yaw))
        self.assertLessEqual(np.linalg.norm(delta[:2]),r.CONF['max_translation_m'])
    def test_ambiguous_scan_and_disabled(self):
        scan=np.ones(72)*4.
        self.assertEqual(len(r.segments(scan,np.zeros(2),0.)),0)
        delta,rec=r.register(scan,np.zeros(2),0.,np.empty((0,2,2)))
        np.testing.assert_array_equal(delta,np.zeros(3));self.assertEqual(rec['reason'],'no_reference')
        calls=[]
        def fake(scan,pos,yaw,goal,proposal):calls.append((pos.copy(),yaw));return np.zeros(3)
        l=r.Localizer(fake,False)
        for i in range(12):
            p=np.array([.01*i,-.02*i]);y=.1*i;l(scan,p,y,p,np.ones(3))
            np.testing.assert_array_equal(calls[-1][0],p);self.assertEqual(calls[-1][1],y)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_register_v88'
        groups=[set(s) for s in r.GROUPS.values()];self.assertFalse(groups[0]&groups[1])
        for group,seeds in r.GROUPS.items():
            rows=[]
            for d,(noise,drop,drift) in r.DOMAINS.items():
                sub=[]
                for i in range(0,len(seeds),5):sub+=json.loads(gzip.decompress((root/f'{group}_{d}_{i//5}.json.gz').read_bytes()))
                self.assertEqual(len(sub),len(seeds)*2)
                for seed in seeds:
                    pair=[x for x in sub if x['layout_seed']==seed]
                    self.assertEqual(set(x['mode'] for x in pair),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in pair)),1)
                    for x in pair:
                        self.assertEqual((x['range_noise_m'],x['range_dropout'],x['drift_enabled']),(noise,drop,drift))
                        self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']))
                        self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                        l=x['localizer'];self.assertEqual(len(l['samples']),len(l['original_estimate']));self.assertEqual(len(l['samples']),sum(x['planner']['executed'].values()))
                        for rec in l['attempts']:
                            self.assertLessEqual(np.linalg.norm(rec['applied'][:2]),r.CONF['max_translation_m'])
                            self.assertLessEqual(abs(rec['applied'][2]),r.CONF['max_rotation_rad'])
                            if rec['reason']!='accepted':np.testing.assert_array_equal(rec['applied'],np.zeros(3))
                        if x['mode']=='frozen':self.assertEqual(l['raw_terminal_m'],l['corrected_terminal_m'])
                rows+=sub
            self.assertEqual(r.summarize(rows),json.loads((root/f'{group}_summary.json').read_text())['results'])
