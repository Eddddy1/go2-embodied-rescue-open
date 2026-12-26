import unittest
import tempfile
from pathlib import Path
import numpy as np
from training_public import terrain_foot_gap_v15 as v
from training_public.terrain_footspace_v04 import JOINT_LIMITS

def test_split_and_gate():
    ss=[s for a in v.SEEDS.values() for s in a];assert len(ss)==len(set(ss))
    b={m:dict(success=0,statuses={}) for m in ('all','fixed','irregular')}
    a={m:dict(success=1,statuses={}) for m in ('all','fixed','irregular')}
    assert v.gate(a,b);a['irregular']['statuses']['CONTACT']=1;assert not v.gate(a,b)

def test_dls_limit():
    for x in (np.zeros((3,3)),np.eye(3),np.ones((3,3))):
        d=v.damped_map(x,np.ones(3))
        assert np.isfinite(d).all() and np.all(np.abs(d)<=JOINT_LIMITS)

def test_actor_and_bad_input():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'a.npz'
        np.savez(p,w0=np.zeros((64,v.DIM),np.float32),b0=np.zeros(64,np.float32),w1=np.zeros((64,64),np.float32),b1=np.zeros(64,np.float32),w2=np.zeros((12,64),np.float32),b2=np.ones(12,np.float32)*2)
        a=v.load(p)
        assert np.array_equal(a(np.zeros(v.DIM)),np.ones(12))
        assert np.array_equal(a(np.full(v.DIM,np.nan)),np.zeros(12))
def test_receipts_and_checkpoint():
    import gzip,json
    root=v.ROOT;path=root/'evidence/terrain_foot_gap_v15.json.gz'
    assert path.exists(), 'missing native PPO receipt'
    j=json.load(gzip.open(path,'rt'))
    assert j['steps']==18432 and len(j['episodes'])==100 and not j['qualified']
    for split in ('validation','test'):
        arms=[j[split][a]['trials'] for a in ('frozen','heuristic','learned')]
        for rows in zip(*arms):
            assert len({r['handoff'] for r in rows})==1
            if rows[0]['handoff']:assert all(r['start_xy']==rows[0]['start_xy'] and r['start_yaw_rad']==rows[0]['start_yaw_rad'] for r in rows)
    f=v.load(root/'models/terrain_foot_gap_v15.npz');assert np.isfinite(f(np.zeros(v.DIM))).all()
class FootGapV15Tests(unittest.TestCase):
    def test_split_and_gate(self):test_split_and_gate()
    def test_dls_limit(self):test_dls_limit()
    def test_actor_and_bad_input(self):test_actor_and_bad_input()
    def test_receipts_and_checkpoint(self):test_receipts_and_checkpoint()

if __name__=='__main__':
    test_split_and_gate();test_dls_limit();test_actor_and_bad_input();test_receipts_and_checkpoint();print('4 tests passed')
