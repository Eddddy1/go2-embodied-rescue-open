# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_stress_v79 as r
from training_public.nav_stress_audit_v81 import audit
class NavStress(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(len(set(r.SEEDS)),24)
        count={f:0 for f in r.FAMILIES}
        for s in r.SEEDS:
            b,g,f=r.family(s);count[f]+=1;self.assertTrue(np.isfinite(b).all())
            if f=='wide_stagger':self.assertTrue(np.all(b[:,3]==.92))
            if f=='wide_U':
                orig,_=r.v64.family(s);self.assertAlmostEqual(b[0,3]-orig[0,3],.12)
        self.assertTrue(all(n==4 for n in count.values()))
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_stress_v79';baseline={}
        for domain,noise in r.DOMAINS.items():
            rows=json.loads(gzip.decompress((root/(domain+'.json.gz')).read_bytes()));report=json.loads((root/(domain+'_summary.json')).read_text())
            self.assertEqual(len(rows),len(r.SEEDS)*len(r.MODES));self.assertEqual(r.summarize(rows),report['results']);self.assertFalse(report['promoted'])
            for seed in r.SEEDS:
                paired=[x for x in rows if x['layout_seed']==seed];self.assertEqual(set(x['mode'] for x in paired),set(r.MODES))
                geom={(x['seed'],x['family'],tuple(x['goal']),x['oracle_grid_path_m'],x['offline_clearance_path_m']) for x in paired};self.assertEqual(len(geom),1)
                if domain=='nominal':baseline[seed]=geom
                else:self.assertEqual(baseline[seed],geom)
                for x in paired:
                    self.assertEqual((x['range_noise_m'],x['range_dropout']),noise);self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    if 'planner' not in x:continue
                    p=x['planner'];self.assertEqual(p['speed_counts'].get('upgraded',0),len(p['speed_upgrades']))
                    if x['mode']!='align_speed':self.assertEqual(len(p['speed_upgrades']),0)
        self.assertEqual(audit(root),json.loads((root/'audit.json').read_text()))
