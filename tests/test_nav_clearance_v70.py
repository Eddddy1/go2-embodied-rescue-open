# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_clearance_v70 as r
class NavClearance(unittest.TestCase):
    def test_inflation_and_cost(self):
        a=r.ClearanceTracker(True);b=r.ClearanceTracker(True,True,True)
        a.evidence[22,30]=5;b.evidence[:]=a.evidence
        self.assertTrue(np.all(b.blocked()[a.blocked()]))
        c=b.cost();self.assertGreater(c[22,36],c[22,45])
        self.assertEqual(r.CONF['live_guard_m'],r.v67.CONF['minimum_clearance_m'])
    def test_exact_old_native_parity(self):
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(r.v3.ROOT/'.asset_cache')
        boxes,goal=r.v64.family(70000)
        m=r.v3.model_scene(cache,'v70_parity',np.c_[boxes,np.zeros(len(boxes))],goal)
        for memory in (False,True):
            a=r.v67.Lookahead(memory);b=r.ClearanceTracker(memory)
            args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=4.,range_noise_m=.025,range_dropout=.025)
            x=r.old.rollout(m,policy_session(cache),None,'identity',71200,'heuristic',navigation_override=a,**args)
            y=r.old.rollout(m,policy_session(cache),None,'identity',71200,'heuristic',navigation_override=b,**args)
            self.assertEqual(x,y);self.assertEqual(a.trace,b.trace);self.assertEqual(a.counts,b.counts)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_clearance_v70';groups=[set(x) for x in r.GROUPS.values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for g,seeds in r.GROUPS.items():
            rows=json.loads(gzip.decompress((root/(g+'.json.gz')).read_bytes()));report=json.loads((root/(g+'_summary.json')).read_text())
            self.assertEqual(len(rows),len(seeds)*len(r.MODES));self.assertEqual(r.summarize(rows),report['results'])
            self.assertFalse(report['promoted']);self.assertEqual(report['config'],r.CONF)
            for seed in seeds:
                paired=[x for x in rows if x['layout_seed']==seed];self.assertEqual(set(x['mode'] for x in paired),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in paired)),1)
                self.assertEqual(len(set(x['offline_clearance_path_m'] for x in paired)),1)
                for x in paired:
                    self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                    if 'planner' not in x:continue
                    p=x['planner'];t=p['audit_trace'];a=p['audit']
                    self.assertEqual(a.get('checks',0),len(t))
                    self.assertEqual(a.get('grid_veto',0),sum(not z[1] for z in t))
                    self.assertEqual(a.get('live_veto',0),sum(not z[2] for z in t))
                    self.assertEqual(a.get('both_veto',0),sum(not z[1] and not z[2] for z in t))
                    self.assertEqual(p['counts'].get('blocked',0),sum(not z[1] or not z[2] for z in t))
                    self.assertEqual(p['counts'].get('translate',0),sum(z[1] and z[2] for z in t))
