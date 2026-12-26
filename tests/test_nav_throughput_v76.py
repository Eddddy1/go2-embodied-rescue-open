# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_throughput_v76 as r
class NavThroughput(unittest.TestCase):
    def test_fast_gate(self):
        b=r.v70.boundary(.55);pos=np.zeros(2);target=np.array([.8,0.]);goal=np.array([3.8,0.]);s=np.full(72,4.)
        self.assertEqual(r.speed_gate(b,s,pos,0.,target,goal)[0],'no_finite_hit')
        s[0]=1.5;self.assertEqual(r.speed_gate(b,s,pos,0.,target,goal)[0],'eligible')
        self.assertEqual(r.speed_gate(b,s,pos,0.,np.array([.3,0.]),goal)[0],'near_target_or_goal')
        self.assertEqual(r.speed_gate(b,s,pos,.3,target,goal)[0],'heading')
        s[int(np.argmin(np.abs(r.old.ANG)))]=.2;self.assertEqual(r.speed_gate(b,s,pos,0.,target,goal)[0],'extra_live')
        b[r.old.cell(np.array([.4,0.]))]=True;self.assertEqual(r.speed_gate(b,s,pos,0.,target,goal)[0],'extra_grid')
    def test_exact_native_parity(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.v3.ROOT/'.asset_cache');boxes,goal=r.v64.family(76000)
        m=r.v3.model_scene(cache,'v76_parity',np.c_[boxes,np.zeros(len(boxes))],goal);args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.025,range_dropout=.025)
        for align in (False,True):
            a=r.v73.StallTracker(False,align);b=r.Throughput(align,False)
            x=r.old.rollout(m,policy_session(cache),None,'identity',77200,'heuristic',navigation_override=a,**args)
            y=r.old.rollout(m,policy_session(cache),None,'identity',77200,'heuristic',navigation_override=b,**args)
            self.assertEqual(x,y);self.assertEqual(a.trace,b.trace);self.assertEqual(a.executed,b.executed)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_throughput_v76';groups=[set(x) for x in r.GROUPS.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for g,seeds in r.GROUPS.items():
            rows=json.loads(gzip.decompress((root/(g+'.json.gz')).read_bytes()));report=json.loads((root/(g+'_summary.json')).read_text())
            self.assertEqual(len(rows),len(seeds)*len(r.MODES));self.assertEqual(r.summarize(rows),report['results']);self.assertFalse(report['promoted']);self.assertEqual(report['config'],r.CONF)
            for seed in seeds:
                paired=[x for x in rows if x['layout_seed']==seed]
                self.assertEqual(set(x['mode'] for x in paired),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in paired)),1)
                for x in paired:
                    self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    if 'planner' not in x:continue
                    p=x['planner'];trace=p['speed_trace'];self.assertEqual(len(trace),sum(p['executed_forward'].values()))
                    self.assertEqual(p['speed_counts'].get('upgraded',0),sum(z[4] for z in trace))
                    for _,reason,nearest,theta,up,cmd,_ in trace:
                        self.assertEqual(cmd[0],.55 if up else .48)
                        if up:self.assertEqual(reason,'eligible');self.assertGreaterEqual(nearest,.60);self.assertLessEqual(abs(theta),.15)
                    if x['mode'] in ('memory_cost','align'):self.assertFalse(any(z[4] for z in trace))
