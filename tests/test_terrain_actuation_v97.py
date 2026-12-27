# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from types import SimpleNamespace
import numpy as np
from training_public import terrain_actuation_v97 as t

class ActuationAuditTest(unittest.TestCase):
    def test_measured_lead_no_oracle_and_bounds(self):
        q=np.zeros(12);prior=np.ones(12);target=np.ones(12);target[1]=-1;prior[2]=.01
        d=t.measured_delta(prior,target,q,True,np.array([20.,0.,20.,0.]))
        np.testing.assert_equal(d[3:6],0.);np.testing.assert_equal(d[9:],0.);self.assertEqual(d[1],0);self.assertEqual(d[2],0);self.assertEqual(d[0],t.CAP)
        np.testing.assert_equal(t.measured_delta(prior,target,q,False,np.ones(4)*20),0.)
    def test_oracle_and_nominal_pd(self):
        q=np.zeros(12);v=np.linspace(-1,1,12);target=np.ones(12)*.15;nom=25*target-.5*v
        e=SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=v),qa=np.arange(12),va=np.arange(12),lo_lim=np.full(12,-1.),hi_lim=np.full(12,1.))
        np.testing.assert_array_equal(t.Audit(1.,'frozen').torque(e,target,25.,.5,nom),nom)
        np.testing.assert_allclose(t.Audit(.7,'frozen').torque(e,target,25.,.5,nom),17.5*target-.5*v)
        np.testing.assert_allclose(t.Audit(.7,'known_gain').torque(e,target,25.,.5,nom),nom)
    def test_archive(self):
        root=t.ROOT/'evidence/actuation_v97'
        for stage in ('v97','v98','v99'):
            rows=[r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))]
            self.assertEqual(len(rows),len(t.tasks(None,None,stage)))
            self.assertEqual(json.loads(json.dumps(t.summarize(rows,stage))),json.loads((root/f'{stage}_summary.json').read_text()))
            for r in rows:
                self.assertEqual(r['motor']['joint_samples'],r['native_substeps']*12)
                self.assertLessEqual(r['motor']['max_applied_torque_Nm'],23.5+1e-8)
                if r['arm']=='frozen':self.assertEqual(r['motor']['corrected_substeps'],0)
                if r['arm']=='known_gain' and r['gain']==1.:self.assertEqual(r['motor']['corrected_substeps'],0)
    def test_full_route_gate(self):
        from training_public.terrain_actuation_gate_v99 import gate
        root=t.ROOT/"evidence/actuation_v97"
        self.assertEqual(gate(json.loads((root/"v99_summary.json").read_text())),json.loads((root/"v99_decision.json").read_text()))
    def test_no_hook_native_parity(self):
        cache=t.ensure_assets(t.ROOT/'.asset_cache');ref=t.fetch_reference(cache/'rough_reference_v04');s=97400
        old=t.v37.worker((cache,ref,s,'nominal','recovery'),first_arm='v32_lower')
        new=t.worker((cache,ref,s,'full','nominal',1.,'frozen'))
        for key in ('scene','gain','motor'):new.pop(key)
        new['arm']='recovery';self.assertEqual(old,new)
if __name__=='__main__':unittest.main()
