# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_drift_v85 as r
class NavDrift(unittest.TestCase):
    def test_injection(self):
        calls=[]
        def fake(scan,pos,yaw,goal,proposal):
            calls.append([pos.copy(),yaw,proposal.copy()]);return np.zeros(3)
        a=r.Drift(fake,True,1);xy=np.zeros(2);scan=np.ones(72);goal=np.ones(2);proposal=np.ones(3)
        a(scan,xy,0.,goal,proposal);a(scan,np.ones(2),0.,goal,proposal)
        np.testing.assert_array_equal(calls[0][0],xy);self.assertEqual(calls[0][1],0.)
        np.testing.assert_allclose(calls[1][0],1.02*np.array([np.cos(.001)-np.sin(.001),np.cos(.001)+np.sin(.001)]))
        self.assertAlmostEqual(calls[1][1],.001);np.testing.assert_array_equal(calls[1][2],np.zeros(3))
        self.assertEqual(a.samples[0][-1],0.)
    def test_native_zero_drift(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.v3.ROOT/'.asset_cache');boxes,goal,_=r.family(85000)
        m=r.v3.model_scene(cache,'v85_parity',np.c_[boxes,np.zeros(len(boxes))],goal)
        args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.08,range_dropout=.20)
        for mode in r.MODES:
            a=r.v82.CensorTracker(mode);b=r.v82.CensorTracker(mode)
            x=r.old.rollout(m,policy_session(cache),None,'identity',86200,'heuristic',navigation_override=a,**args)
            wrapper=r.Drift(b,False,1)
            y=r.old.rollout(m,policy_session(cache),None,'identity',86200,'heuristic',navigation_override=wrapper,**args)
            self.assertEqual(x,y);self.assertEqual(a.trace,b.trace);self.assertEqual(a.speed_trace,b.speed_trace);self.assertEqual(wrapper.peak,0.)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_drift_v85';rows=[]
        for d,(noise,drop,drift) in r.DOMAINS.items():
            sub=[]
            for i in range(2):sub+=json.loads(gzip.decompress((root/f'{d}_{i}.json.gz').read_bytes()))
            self.assertEqual(len(sub),len(r.SEEDS)*2)
            for seed in r.SEEDS:
                pair=[x for x in sub if x['layout_seed']==seed]
                self.assertEqual(set(x['mode'] for x in pair),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in pair)),1)
                for x in pair:
                    self.assertEqual((x['range_noise_m'],x['range_dropout'],x['drift_enabled']),(noise,drop,drift))
                    self.assertEqual(x['drift_sign'],r.drift_sign(seed));self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']))
                    self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    ds=x['drift']['samples'];self.assertEqual(ds[0][-1],0.);self.assertEqual(len(ds),sum(x['planner']['executed'].values()))
                    self.assertAlmostEqual(ds[-1][-2],(len(ds)-1)*.001*x['drift_sign'] if drift else 0.)
                    self.assertEqual(x['drift']['peak_offset_m'],max(s[-1] for s in ds))
            rows+=sub
        report=json.loads((root/'summary.json').read_text());self.assertEqual(r.summarize(rows),report['results']);self.assertFalse(report['promoted'])
