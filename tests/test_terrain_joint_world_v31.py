import unittest,json,hashlib,math
import numpy as np
import torch
from training_public import terrain_joint_world_v31 as v
from training_public.terrain_response_world_pack_v28 import read_courses,read_pairs

# Offline metrics are accumulated with FP32 kernels, whose final bits can
# differ across CPU instruction paths. These limits are only for comparing
# aggregate continuous error measurements, never for native records,
# classification counts/accuracies, or the predeclared qualification gates.
CONTINUOUS = {
    'xy_mae_m':1e-7, 'z_mae_m':1e-7, 'joint_mae_rad':1e-7,
    'velocity_mae':1e-7, 'contact_joint_mae_rad':1e-7,
    'swing_joint_mae_rad':1e-7, 'response_joint_mae_rad':1e-7,
    'response_xy_mae_m':1e-7, 'mean_pred_abs_response_rad':1e-7,
    'log_load_mae':1e-6, 'orientation_mae_deg':1e-4,
}

def assert_cross_runner_metrics(test,actual,archive,path=()):
    test.assertIs(type(actual),type(archive),path)
    if isinstance(archive,dict):
        test.assertEqual(actual.keys(),archive.keys(),path)
        for k in archive:assert_cross_runner_metrics(test,actual[k],archive[k],path+(k,))
    elif isinstance(archive,list):
        test.assertEqual(len(actual),len(archive),path)
        for i,(a,b) in enumerate(zip(actual,archive)):assert_cross_runner_metrics(test,a,b,path+(i,))
    elif isinstance(archive,float) and path and path[-1] in CONTINUOUS:
        atol=CONTINUOUS[path[-1]]
        test.assertTrue(math.isfinite(actual) and math.isfinite(archive),path)
        test.assertTrue(math.isclose(actual,archive,rel_tol=1e-6,abs_tol=atol),
                        f'{path}: actual={actual}, archive={archive}, abs_tol={atol}, rel_tol=1e-6')
    else:test.assertEqual(actual,archive,path)

class JointWorldTests(unittest.TestCase):
    def test_disjoint_seed_groups(self):
        seeds=set(sum(v.SEEDS.values(),[]))
        old=set(sum(v.v25.FRESH.values(),[]))
        for split in v.v28.SEEDS.values():old.update(sum(split.values(),[]))
        for split in v.v28.w24.SEEDS.values():old.update(sum(split.values(),[]))
        self.assertEqual(len(seeds),10);self.assertFalse(seeds&old)
    def test_physical_integration_and_bounds(self):
        m=v.new_model();b=m.base
        s=torch.zeros(2,63);s[:,3]=1;s[:,37:41]=torch.tensor([-.3,.3,-.2,.2]);a=torch.zeros(2,12);c=torch.ones(2,7)
        z,_=m(s,a,c);q,_=b(s,a,c)
        self.assertTrue(torch.all(torch.abs(z[:,19:37]-q[:,19:37])<=m.vel_cap+1e-6))
        torch.testing.assert_close(z[:,:3],s[:,:3]+.01*(s[:,19:22]+z[:,19:22]))
        torch.testing.assert_close(torch.linalg.vector_norm(z[:,3:7],dim=1),torch.ones(2))
        self.assertTrue(torch.all(z[:,38]>=z[:,37]))
        self.assertTrue(torch.all(z[:,40]>=z[:,39]))
        z.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.head.parameters()))
        self.assertTrue(all(p.grad is None for p in m.base.parameters()))
    def test_archive_model_and_gates(self):
        root=v.ROOT/'evidence/joint_world_v31'
        j=json.loads((root/'summary.json').read_text())
        eps=read_courses(root/'test');pairs=read_pairs(root/'test')
        self.assertEqual(v.v28.counts(eps,pairs),j['test_native'])
        self.assertEqual({r['seed'] for _,r,z in eps},set(sum(v.SEEDS.values(),[])))
        self.assertEqual(len(eps),20)
        from collections import Counter
        self.assertEqual(Counter((q['loaded'],q['transition']) for q in pairs),{(l,t):60 for l in (False,True) for t in (False,True)})
        for q in pairs:
            np.testing.assert_array_equal(q['minus']['state'][0],q['plus']['state'][0])
            self.assertTrue(v.v28.complete(q))
            np.testing.assert_allclose(q['plus']['requested'][:,q['joint']]-q['minus']['requested'][:,q['joint']],.08,atol=1e-12)
            np.testing.assert_array_less(np.abs(q['plus']['action'][:,q['joint']]-q['minus']['action'][:,q['joint']]),.080000001)
        for name in v.VARIANTS:
            path=v.MODELS/f'terrain_joint_world_{name}_v31.npz'
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),j['training'][name]['checkpoint_sha256'])
            m=v.load_model(path)
            self.assertEqual(v.gates(j['test_state'],j['test_response'],j['test_native'],name),j['gates'][name])
            x,l=m.predict(eps[0][2]['state'][:2],eps[0][2]['action'][:2],np.tile(eps[0][2]['condition'],(2,1)))
            self.assertTrue(np.isfinite(x).all());self.assertTrue(np.isfinite(l).all())
        self.assertTrue(j['gates']['joint']['qualified'])
        self.assertTrue(j['gates']['no_anchor']['qualified'])
        self.assertFalse(j['route_promotion'])
        # Exact same-runner repeat; compare FP32 continuous metrics to the
        # immutable archive at explicit cross-CPU tolerances. Discrete outcomes,
        # counts, native data, sign/contact classification rates, and the full
        # recomputed gate structure remain exact (no threshold changes).
        torch.set_num_threads(1)
        replay=v.evaluate(v.MODELS,eps,pairs,j['training'])
        repeat=v.evaluate(v.MODELS,eps,pairs,j['training'])
        for key in ('test_native','test_state','test_response','test_response_strata','gates'):
            self.assertEqual(replay[key],repeat[key])
            if key in ('test_native','gates'):self.assertEqual(replay[key],j[key])
            else:assert_cross_runner_metrics(self,replay[key],j[key],(key,))
        assert_cross_runner_metrics(self,{'xy_mae_m':0.003483721},{'xy_mae_m':0.003483720})
        with self.assertRaises(AssertionError):
            assert_cross_runner_metrics(self,{'xy_mae_m':0.003484},{'xy_mae_m':0.0034837})
        with self.assertRaises(AssertionError):
            assert_cross_runner_metrics(self,{'sign_accuracy':0.999},{'sign_accuracy':1.0})
        with self.assertRaises(AssertionError):
            assert_cross_runner_metrics(self,{'qualified':False},{'qualified':True})

if __name__=='__main__':unittest.main()
