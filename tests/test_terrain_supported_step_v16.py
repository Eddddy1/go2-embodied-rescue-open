import unittest
import numpy as np
from types import SimpleNamespace
from training_public import terrain_supported_step_v16 as v

def test_disjoint_and_dls():
    s=[x for a in v.SPLITS.values() for x in a];assert len(s)==len(set(s))
    for J in (np.zeros((3,3)),np.eye(3),np.ones((3,3))):
        d=v.solve(J,np.ones(3))
        assert np.isfinite(d).all() and np.all(abs(d)<=v.STEP_LIMIT)

def test_support_requires_four():
    f=np.zeros((4,8));f[:,0]=10
    e=SimpleNamespace(data=SimpleNamespace(qvel=np.zeros(6),xmat=np.array([[1,0,0,0,1,0,0,0,1]])),base=0,envelope=SimpleNamespace(bounds=lambda d:(np.array([0,-.7,0]),np.array([0,.7,0]))))
    assert v.support_ok(e,(f,0));f[0,0]=0;assert not v.support_ok(e,(f,0))

def test_gate_strict_risk():
    a={m:dict(success=1,statuses={}) for m in ('all','fixed','irregular')}
    b={m:dict(success=0,statuses={}) for m in ('all','fixed','irregular')}
    assert v.gate(a,b)
    a['irregular']['statuses']['CONTACT']=1
    assert not v.gate(a,b)
class SupportedStepV16Tests(unittest.TestCase):
    def test_disjoint_and_dls(self):test_disjoint_and_dls()
    def test_support_requires_four(self):test_support_requires_four()
    def test_gate_strict_risk(self):test_gate_strict_risk()
    def test_numeric_model_and_receipts(self):
        import gzip,json
        from benchmark.fetch_assets import ROOT
        r=json.loads(gzip.decompress((ROOT/"evidence/terrain_supported_step_v16.json.gz").read_bytes()))
        self.assertEqual(r["training"]["labels"],25)
        self.assertEqual(r["training"]["branch_native_substeps"],176000)
        self.assertEqual(r["training"]["updates"],1000)
        with np.load(ROOT/"evidence/terrain_supported_step_labels_v16.npz",allow_pickle=False) as z:
            self.assertEqual(z["x"].shape,(25,96));self.assertEqual(np.bincount(z["class"],minlength=8).tolist(),r["training"]["class_counts"])
        self.assertIn(v.load_actor(ROOT/"models/terrain_supported_step_v16.npz")(np.zeros(96,np.float32)),range(8))
        for split in ("validation","test"):
            arms=[r[split][k]["trials"] for k in ("frozen","analytic","learned")]
            for rows in zip(*arms):
                self.assertEqual(len({x["seed"] for x in rows}),1)
                self.assertEqual(len({x["onset"] for x in rows}),1)
                if rows[0]["onset"]:
                    self.assertEqual(len({x["onset_sha256"] for x in rows}),1)
                self.assertFalse(any(x["success"] for x in rows))
        self.assertFalse(r["qualified"]);self.assertFalse(r["route_promotion"])

if __name__=='__main__':
    test_disjoint_and_dls();test_support_requires_four();test_gate_strict_risk();print('3 tests passed')
