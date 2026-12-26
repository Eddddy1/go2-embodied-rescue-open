# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_censor_v82 as r
class NavCensor(unittest.TestCase):
    def test_map_and_copies(self):
        a=r.CensorTracker('frozen');b=r.CensorTracker('censor');c=r.CensorTracker('censor_unknown');scan=np.full(72,4.);scan[int(np.argmin(np.abs(r.old.ANG)))]=3.75;original=scan.copy()
        for x in (a,b,c):x.update(scan,np.zeros(2),0.)
        np.testing.assert_array_equal(scan,original)
        self.assertTrue((a.evidence>=2).any());self.assertFalse((b.evidence>=2).any());self.assertFalse((c.evidence!=0).any())
        q=r.RayAudit();clean=np.array([4.,4.,2.,2.]);noisy=np.array([3.75,3.67,2.1,4.]);q(clean,noisy,np.array([0,0,0,1],bool),np.zeros(2),0.)
        self.assertEqual(q.counts['sentinel_old_hit'],2);self.assertEqual(q.counts['sentinel_new_hit'],1);self.assertEqual(q.counts['near_new_hit'],1)
    def test_observer_native_parity(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.v3.ROOT/'.asset_cache');boxes,goal,_=r.family(82000)
        m=r.v3.model_scene(cache,'v82_parity',np.c_[boxes,np.zeros(len(boxes))],goal);args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.08,range_dropout=.20)
        a=r.v76.Throughput(True,True);b=r.CensorTracker('frozen');audit=r.RayAudit()
        x=r.old.rollout(m,policy_session(cache),None,'identity',83200,'heuristic',navigation_override=a,**args)
        y=r.old.rollout(m,policy_session(cache),None,'identity',83200,'heuristic',navigation_override=b,range_observer=audit,**args)
        self.assertEqual(x,y);self.assertEqual(a.trace,b.trace);self.assertEqual(a.speed_trace,b.speed_trace);self.assertEqual(audit.counts['rays'],50*72)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_censor_v82';groups=[set(x) for x in r.GROUPS.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for g,seeds in r.GROUPS.items():
            rows=[]
            for d,noise in r.DOMAINS.items():
                rr=json.loads(gzip.decompress((root/(g+'_'+d+'.json.gz')).read_bytes()));rows+=rr
                self.assertEqual(len(rr),len(seeds)*len(r.MODES))
                for seed in seeds:
                    paired=[x for x in rr if x['layout_seed']==seed];self.assertEqual(set(x['mode'] for x in paired),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in paired)),1)
                    for x in paired:
                        self.assertEqual((x['range_noise_m'],x['range_dropout']),noise);self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                        counts=x['rays']['counts'];self.assertLessEqual(counts['sentinel_new_hit'],counts['sentinel_old_hit']);self.assertEqual(counts['rays'],72*(sum(x['planner']['executed'].values())))
                        for s in x['rays']['samples']:self.assertEqual(len(s['clean']),72);self.assertEqual(len(s['noisy']),72)
            report=json.loads((root/(g+'_summary.json')).read_text());self.assertEqual(r.summarize(rows),report['results']);self.assertFalse(report['promoted'])
