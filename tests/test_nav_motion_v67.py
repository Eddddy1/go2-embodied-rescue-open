# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_motion_v67 as r,nav_motion_probe_v67 as p
class NavMotion(unittest.TestCase):
    def test_segment_collision_corner_and_bounds(self):
        b=np.zeros_like(r.old.grid(np.empty((0,5))))
        c=(10,10);a=r.old.point(c);d=r.old.point((11,11))
        self.assertTrue(r.segment_clear(b,a,d))
        b[10,11]=True
        self.assertFalse(r.segment_clear(b,a,d))
        self.assertFalse(r.segment_clear(b,a,np.array([20.,20.])))
        scan=np.full(72,4.);i=int(np.argmin(np.abs(r.old.ANG)));scan[i]=.18
        self.assertFalse(r.live_clear(scan,0.,np.array([1.,0.]),.42))
    def test_controller_forward_and_guard(self):
        g=r.Lookahead(True);scan=np.full(72,4.);pos=np.zeros(2);goal=np.array([3.8,0.])
        cmd=g(scan,pos,0.,goal,np.zeros(3))
        self.assertEqual(cmd[0],r.CONF['forward_m_s'])
        i=int(np.argmin(np.abs(r.old.ANG)));scan[i]=.2
        cmd=g(scan,pos,0.,goal,np.zeros(3))
        self.assertEqual(cmd[0],0.)
    def test_evidence(self):
        root=r.v3.ROOT/'evidence/nav_motion_v67'
        probes=json.loads((root/'probe.json').read_text())
        self.assertEqual(len(probes),len(p.SEEDS)*len(p.COMMANDS))
        for row in probes:
            self.assertEqual(row['native_steps'],2500)
            self.assertTrue(row['numeric_valid']);self.assertFalse(any(row['warnings']))
        sets=[set(x) for x in r.GROUPS.values()]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        for group,seeds in r.GROUPS.items():
            rows=json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes()))
            summary=json.loads((root/(group+'_summary.json')).read_text())
            self.assertEqual(len(rows),len(seeds)*len(r.MODES));self.assertEqual(r.summarize(rows),summary['results'])
            self.assertFalse(summary['promoted']);self.assertEqual(summary['config'],r.CONF)
            for s in seeds:
                subset=[x for x in rows if x['layout_seed']==s]
                self.assertEqual(set(x['mode'] for x in subset),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in subset)),1)
                for x in subset:
                    self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']))
                    self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    self.assertIsNotNone(x['oracle_grid_path_m'])
