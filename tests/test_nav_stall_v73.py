# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_stall_v73 as r
class NavStall(unittest.TestCase):
    def test_turn_guard(self):
        b=r.v70.boundary(.55);pos=np.zeros(2);s=np.full(72,4.)
        self.assertFalse(r.turn_clear(b,s,pos,0.))
        s[0]=1.5;self.assertTrue(r.turn_clear(b,s,pos,0.))
        s[int(np.argmin(np.abs(r.old.ANG)))]=.2
        self.assertFalse(r.turn_clear(b,s,pos,0.))
    def test_exact_reference_native(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.v3.ROOT/'.asset_cache')
        boxes,goal=r.v64.family(73001)
        m=r.v3.model_scene(cache,'v73_parity',np.c_[boxes,np.zeros(len(boxes))],goal)
        a=r.v70.ClearanceTracker(True,True,True);b=r.StallTracker()
        args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.025,range_dropout=.025)
        x=r.old.rollout(m,policy_session(cache),None,'identity',74201,'heuristic',navigation_override=a,**args)
        y=r.old.rollout(m,policy_session(cache),None,'identity',74201,'heuristic',navigation_override=b,**args)
        self.assertEqual(x,y);self.assertEqual(a.trace,b.trace);self.assertEqual(a.counts,b.executed)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_stall_v73';groups=[set(x) for x in r.GROUPS.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for g,seeds in r.GROUPS.items():
            rows=json.loads(gzip.decompress((root/(g+'.json.gz')).read_bytes()));report=json.loads((root/(g+'_summary.json')).read_text())
            self.assertEqual(len(rows),len(seeds)*len(r.MODES));self.assertEqual(r.summarize(rows),report['results']);self.assertFalse(report['promoted'])
            self.assertEqual(report['config'],r.CONF)
            for seed in seeds:
                paired=[x for x in rows if x['layout_seed']==seed]
                self.assertEqual(set(x['mode'] for x in paired),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in paired)),1)
                for x in paired:
                    self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    if 'planner' not in x:continue
                    p=x['planner'];self.assertEqual(sum(p['proposal_counts'].values()),sum(p['executed'].values()))
                    self.assertEqual(p['interventions'].get('align_turn',0),sum(z[1]=='align_turn' for z in p['exec_trace']))
                    self.assertEqual(p['interventions'].get('reselect_changed',0),sum(z[1]=='reselect_hold' for z in p['exec_trace']))
                    for t,kind,cmd,*_ in p['exec_trace']:
                        self.assertEqual(cmd[:2],[0.,0.]);self.assertLessEqual(abs(cmd[2]),.8)
                        if kind=='align_turn':
                            d=next(z for z in p['stall_trace'] if z[0]==t);self.assertTrue(all(d[3:6]))
                    if x['mode']=='memory_cost':self.assertFalse(p['exec_trace'])
