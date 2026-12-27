# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_observable_v94 as r
class Observability(unittest.TestCase):
    def test_single_wall_unobservable_tangent(self):
        # Analytic single straight wall only; the tangent is not measurable.
        ang=np.arange(360)*2*np.pi/360;c=np.cos(ang);s=np.sin(ang)
        d=(1.4-r.old.CFG['sensor_origin_forward_m'])/np.where(c>1e-6,c,np.nan)
        valid=(c>.5)&(abs(d*s)<1.)
        scan=np.where(valid,d,4.)
        ref=np.array([[[1.4,y],[1.4,y+.12]] for y in np.arange(-1.,.89,.12)])
        pos=np.array([.045,.08]);yaw=.015
        full,fr=r.v88.register(scan,pos,yaw,ref)
        delta,rec=r.v88.register(scan,pos,yaw,ref,projected=True)
        self.assertEqual(fr['reason'],'degenerate');np.testing.assert_array_equal(full,np.zeros(3))
        self.assertEqual(rec['reason'],'accepted');self.assertEqual(rec['observable_rank'],2)
        self.assertAlmostEqual(delta[1],0.,places=10);self.assertLess(abs(pos[0]+delta[0]),abs(pos[0]))
        self.assertLess(abs(yaw+delta[2]),abs(yaw));self.assertLess(rec['weak_component_norm'],1e-10)
    def test_truth_observer_native_parity(self):
        cache=r.ensure_assets(r.v3.ROOT/'.asset_cache');boxes,goal,_=r.family(94000)
        m=r.v3.model_scene(cache,'v94_parity',np.c_[boxes,np.zeros(len(boxes))],goal)
        args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.08,range_dropout=.20)
        for mode in ('frozen','projected360'):
            a=r.ProjectedLocalizer(r.v82.CensorTracker('censor'),mode);b=r.ProjectedLocalizer(r.v82.CensorTracker('censor'),mode)
            obs=r.PhysicalAudit()
            x=r.old.rollout(m,r.policy_session(cache),None,'parity',95200,'heuristic',navigation_override=a,auxiliary_scan_observer=a.observe,**args)
            y=r.old.rollout(m,r.policy_session(cache),None,'parity',95200,'heuristic',navigation_override=b,auxiliary_scan_observer=b.observe,pose_audit_observer=obs,**args)
            self.assertEqual(x,y);self.assertEqual(a.samples,b.samples);self.assertEqual(a.receipt,b.receipt);self.assertEqual(len(obs.samples),len(b.samples))
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_observable_v94'
        for group,seeds in r.GROUPS.items():
            rows=[]
            for d,(noise,drop,drift) in r.DOMAINS.items():
                sub=[]
                for i in range(0,len(seeds),4):sub+=json.loads(gzip.decompress((root/f'{group}_{d}_{i//4}.json.gz').read_bytes()))
                self.assertEqual(len(sub),len(seeds)*3)
                for seed in seeds:
                    pair=[x for x in sub if x['layout_seed']==seed];self.assertEqual(set(x['mode'] for x in pair),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in pair)),1)
                    for x in pair:
                        self.assertEqual((x['range_noise_m'],x['range_dropout'],x['drift_enabled']),(noise,drop,drift))
                        self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                        loc=x['localizer'];truth=x['physical_pose'];self.assertEqual(len(loc['samples']),len(truth['samples']))
                        self.assertAlmostEqual(truth['corrected_terminal_m'],np.linalg.norm(np.array(loc['samples'][-1][3])-truth['samples'][-1][1]))
                        self.assertEqual(x['auxiliary']['extra_casts'],x['auxiliary']['frames']*288)
                        for rec in loc['attempts']:
                            self.assertLessEqual(np.linalg.norm(rec['applied'][:2]),r.CONF['max_translation_m']);self.assertLessEqual(abs(rec['applied'][2]),r.CONF['max_rotation_rad'])
                            if rec['reason']!='accepted':np.testing.assert_array_equal(rec['applied'],np.zeros(3))
                            if rec['reason']=='accepted' and x['mode']=='projected360':
                                self.assertIn(rec['observable_rank'],(1,2,3));self.assertLess(rec['weak_component_norm'],1e-9)
                rows+=sub
            self.assertEqual(r.summarize(rows),json.loads((root/f'{group}_summary.json').read_text())['results'])
