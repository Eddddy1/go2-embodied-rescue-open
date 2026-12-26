import unittest,gzip
import lzma,json,hashlib
import numpy as np
from training_public import terrain_direct_gait_v20 as v
def test_splits_phase():
    s=[i for a in v.SEEDS.values() for g in a for i in g]
    assert len(s)==len(set(s));assert np.allclose(v.path(0),v.path(1))
    assert v.path(.8)[2]>0
    assert np.allclose(v.phases(0),[0,.5,.5,0])
def test_checkpoint_evidence():
    p=v.ROOT/'evidence/terrain_direct_gait_v20.json.xz'
    assert p.exists(), 'missing frozen oscillator evidence'
    if p.exists():
        raw=lzma.decompress(p.read_bytes());assert hashlib.sha256(raw).hexdigest()=='73abfadc4e77ce860ba9b52e78c385e11d498df70260ca9a6e7aa262152774f6'
        j=json.loads(raw);assert j['steps']==9216 and len(j['stages'])==1 and not j['qualified']
        f=v.load_actor(v.ROOT/'models/terrain_direct_gait_v20.npz');assert f(np.zeros(v.DIM)).shape==(12,)
class DirectGaitV20Tests(unittest.TestCase):
    def test_splits_phase(self):test_splits_phase()
    def test_checkpoint_evidence(self):test_checkpoint_evidence()
    def test_exact_locked_audit(self):
        p=v.ROOT/'evidence/terrain_direct_gait_audit_v20.json.gz'
        r=json.loads(gzip.decompress(p.read_bytes()))
        self.assertEqual((r['n'],r['matched'],r['warnings'],r['audited_native_substeps']),(120,120,0,277112))
        self.assertLessEqual(r['max_normal_force_N'],10000)

if __name__=='__main__':
    test_splits_phase();test_checkpoint_evidence();print('2 tests passed')
