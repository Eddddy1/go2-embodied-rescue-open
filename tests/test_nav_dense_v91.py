# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
import numpy as np
from training_public import nav_dense_v91 as r
class DenseScan(unittest.TestCase):
    def test_no_dense_navigation_input(self):
        calls=[]
        def fake(scan,pos,yaw,goal,proposal):calls.append(scan.copy());return np.zeros(3)
        x=r.DensityLocalizer(fake,'registered360');dense=np.ones(360);raw=np.linspace(1,3,72);dense[::5]=raw
        x.observe(0,dense);x(raw,np.zeros(2),0.,np.ones(2),np.zeros(3))
        np.testing.assert_array_equal(calls[0],raw);self.assertEqual(x.aux_receipt[0]['extra_casts'],288)
        self.assertEqual(len(r.v88.points(dense)[0]),360)
    def test_native_auxiliary_parity(self):
        cache=r.ensure_assets(r.v3.ROOT/'.asset_cache');boxes,goal,_=r.family(91000)
        m=r.v3.model_scene(cache,'v91_parity',np.c_[boxes,np.zeros(len(boxes))],goal)
        args=dict(goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=5.,range_noise_m=.08,range_dropout=.20)
        for mode in ('frozen','registered72'):
            a=r.v82.CensorTracker('censor');b=r.v82.CensorTracker('censor')
            x=r.v88.Localizer(a,mode!='frozen');y=r.DensityLocalizer(b,mode)
            xrow=r.old.rollout(m,r.policy_session(cache),None,'parity',92200,'heuristic',navigation_override=x,**args)
            yrow=r.old.rollout(m,r.policy_session(cache),None,'parity',92200,'heuristic',navigation_override=y,auxiliary_scan_observer=y.observe,**args)
            self.assertEqual(xrow,yrow);self.assertEqual(a.trace,b.trace);self.assertEqual(x.samples,y.samples);self.assertEqual(x.receipt,y.receipt)
            self.assertEqual(len(y.aux_receipt),5);self.assertEqual(sum(s['extra_casts'] for s in y.aux_receipt),1440)
    def test_archive(self):
        root=r.v3.ROOT/'evidence/nav_dense_v91'
        for group,seeds in r.GROUPS.items():
            rows=[]
            for d,(noise,drop,drift) in r.DOMAINS.items():
                sub=[]
                for i in range(0,len(seeds),4):sub+=json.loads(gzip.decompress((root/f'{group}_{d}_{i//4}.json.gz').read_bytes()))
                self.assertEqual(len(sub),len(seeds)*3)
                for seed in seeds:
                    pair=[x for x in sub if x['layout_seed']==seed]
                    self.assertEqual(set(x['mode'] for x in pair),set(r.MODES));self.assertEqual(len(set(x['seed'] for x in pair)),1)
                    for x in pair:
                        self.assertEqual((x['range_noise_m'],x['range_dropout'],x['drift_enabled']),(noise,drop,drift))
                        self.assertTrue(x['numeric_valid']);self.assertFalse(any(x['warnings']));self.assertAlmostEqual(x['native_steps']*x['dt_s'],x['duration_s'],places=3)
                        l=x['localizer'];a=x['auxiliary'];self.assertEqual(len(l['samples']),len(l['original_estimate']));self.assertEqual(a['frames'],len(l['attempts']));self.assertEqual(a['extra_casts'],a['frames']*288)
                        for z in a['receipts']:
                            self.assertLessEqual(z['original_finite'],z['dense_finite']);self.assertEqual(z['extra_casts'],288)
                        for rec in l['attempts']:
                            self.assertLessEqual(np.linalg.norm(rec['applied'][:2]),r.CONF['max_translation_m']);self.assertLessEqual(abs(rec['applied'][2]),r.CONF['max_rotation_rad'])
                            if rec['reason']!='accepted':np.testing.assert_array_equal(rec['applied'],np.zeros(3))
                rows+=sub
            self.assertEqual(r.summarize(rows),json.loads((root/f'{group}_summary.json').read_text())['results'])
    def test_replay_matches_archived_native_outcome(self):
        root=r.v3.ROOT/'evidence'
        with open(root/'nav_v93_replay/replay_receipt.json') as f:receipt=json.load(f)
        oldrows=json.loads(gzip.decompress((root/'nav_drift_v85/extreme_0.json.gz').read_bytes()))
        self.assertEqual(len(receipt),2)
        for x in receipt:
            y=next(z for z in oldrows if z['layout_seed']==85001 and z['mode']==x['mode'])
            for k in ('status','success','duration_s','goal_error_m','travel_m','native_steps','numeric_valid','warnings'):self.assertEqual(x[k],y[k])
        self.assertEqual(sum(x['native_steps'] for x in receipt),37590)
        self.assertGreater((root/'nav_v93_replay/matched_range_replay.mp4').stat().st_size,10000)
