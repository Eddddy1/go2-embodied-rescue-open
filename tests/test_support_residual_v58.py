# SPDX-License-Identifier: Apache-2.0
import unittest,json,numpy as np,torch
from training_public import support_residual_v58 as r
class SupportResidual(unittest.TestCase):
    def test_new_groups_and_frozen_identity(self):
        groups=[set(s) for s in r.GROUPS.values()]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertFalse(set.union(*groups)&set.union(*(set(s) for s in r.data.GROUPS.values())))
        d=r.ROOT/'evidence/support_residual_v58';b=r.base()
        for g,s in r.GROUPS.items():
            q=r.data.read(d,g);self.assertEqual(set(np.unique(q['scene'])),set(s))
            self.assertEqual(len(q['scene']),len(s)*100)
            np.testing.assert_array_equal(q['x'],q['extra'][...,:151])
        q=r.data.read(d,'test_nominal');m=r.net()
        p=r.probs(b,m,q,'uncertainty_residual',torch.zeros(166),torch.ones(166))
        np.testing.assert_array_equal(p,r.v3.predict(b[0],q['x'],b[1],b[2]))
    def test_locked_results_and_weights(self):
        d=r.ROOT/'evidence/support_residual_v58';j=json.loads((d/'summary.json').read_text())
        b=r.base()
        for g in r.TEST:
            q=r.data.read(d,g)
            with np.load(d/g/'predictions.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(q['labels'],z['label']);np.testing.assert_array_equal(q['scene'],z['scene'])
                for mode,s in j['selection'].items():
                    pp=z[mode+'_prob'] if mode in r.MODES else z['frozen_prob']
                    measured=r.v3.with_ci(q['labels'],r.v3.gated_probs(pp,q['gstats'],s['gate']),s['threshold'],q['scene'],r.CONF['bootstrap_samples'])
                    self.assertEqual(measured,j['tests'][g][mode])
                    if mode in r.MODES:
                        self.assertEqual(s['sha256'],r.v3.sha(d/(mode+'_weights.npz')))
                        m,mn,sd=r.load(d/(mode+'_weights.npz'))
                        np.testing.assert_allclose(r.probs(b,m,q,mode,mn,sd),pp,atol=2e-5,rtol=1e-4)
                        with torch.no_grad():
                            self.assertTrue(torch.all(r.delta(m,r.inputs(q,mode),mn,sd).abs()<=r.CONF['delta_bound']))
        for mode,passed in j['candidate_pass'].items():
            self.assertEqual(passed,all(r.gate_pass(v[mode]) and v[mode]['supported_recall']>=v['frozen_original']['supported_recall'] for v in j['tests'].values()))
        self.assertFalse(j['promoted'])
