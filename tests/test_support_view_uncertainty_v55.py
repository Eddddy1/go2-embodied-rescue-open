# SPDX-License-Identifier: Apache-2.0
import unittest,json,numpy as np
from training_public import support_view_uncertainty_v55 as r
class SupportUncertainty(unittest.TestCase):
    def test_groups_and_features(self):
        d=r.ROOT/'evidence/support_view_uncertainty_v55';groups=[set(s) for s in r.GROUPS.values()]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        for g,s in r.GROUPS.items():
            q=r.read(d,g);self.assertEqual(set(np.unique(q['scene'])),set(s))
            self.assertEqual(len(q['scene']),len(s)*r.CONF['frames_per_scene'])
            self.assertEqual(q['x'].shape[-1],151);self.assertEqual(q['extra'].shape[-1],166)
            np.testing.assert_array_equal(q['extra'][...,:151],q['x'])
            self.assertTrue(np.isfinite(q['extra']).all())
    def test_locked_predictions_and_weights(self):
        d=r.ROOT/'evidence/support_view_uncertainty_v55';j=json.loads((d/'summary.json').read_text());self.assertFalse(j['promoted'])
        b=json.loads((r.ROOT/'evidence/support_v03_dual_results.json').read_text())['selected']
        for g in ('test_nominal','test_stress','test_extreme'):
            q=r.read(d,g)
            with np.load(d/g/'predictions.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(q['labels'],z['label']);np.testing.assert_array_equal(q['scene'],z['scene'])
                for a,p in [('frozen_v03_dual','frozen_prob'),('x','x_prob'),('extra','extra_prob')]:
                    conf=b if a=='frozen_v03_dual' else j['selection'][a]
                    m=r.v3.with_ci(q['labels'],r.v3.gated_probs(z[p],q['gstats'],conf['gate']),conf['threshold'],q['scene'],r.CONF['bootstrap_samples'])
                    self.assertEqual(m,j['tests'][g][a])
                    if a!='frozen_v03_dual':
                        model,mean,std=r.load(d/(a+'_weights.npz'),conf['D'])
                        np.testing.assert_allclose(r.predict(model,q[a][:8],mean,std),z[p][:8],atol=2e-5,rtol=1e-4)
        self.assertFalse(j['gate'])
if __name__=='__main__':unittest.main()
