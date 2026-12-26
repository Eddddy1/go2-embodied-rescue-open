import unittest
import numpy as np
from types import SimpleNamespace
from training_public import terrain_lateral_entry_v14 as v

def test_split_and_gate():
    seeds=[s for rows in v.SEEDS.values() for s in rows]
    assert len(seeds)==len(set(seeds))
    b={m:dict(success=0,statuses={}) for m in ('all','fixed','irregular')}
    a={m:dict(success=1,statuses={}) for m in ('all','fixed','irregular')}
    assert v.gate(a,b)
    a['irregular']['statuses']['BODY_CLEARANCE_EXIT']=1
    assert not v.gate(a,b)
def test_rate_limit():
    p=v.CANDIDATES[0];last=np.zeros(3)
    c=v.command(None,np.array([1.,-1.,1.]),p,None,last)
    assert np.allclose(c,[.22,-.22,.4])
def test_entrance():
    e=SimpleNamespace(base=0,data=SimpleNamespace(qpos=np.array([.65,-.47,.34]),qvel=np.array([.3,0,0]),xmat=np.array([[1,0,0,0,1,0,0,0,1]])))
    assert v.entrance(e)
    e.data.qvel[1]=.2
    assert not v.entrance(e)
def test_archive():
    import hashlib,lzma,json
    from pathlib import Path
    a=Path(v.ROOT)/'evidence/terrain_lateral_entry_v14.json.xz'
    assert a.exists(), 'missing frozen native receipt'
    raw=lzma.decompress(a.read_bytes())
    assert hashlib.sha256(raw).hexdigest()=='084388db6b1a51f96213aecf9f4acfbdb8e3f9865a3a7cc89460a24761485afe'
    report=json.loads(raw);assert not report['validation_gate'] and not report['test_gate']
    assert sum(len(q['trials']) for q in report['development'])+sum(len(q['trials']) for split in ('validation','test') for q in report[split].values())==58
class LateralEntryV14Tests(unittest.TestCase):
    def test_split_and_gate(self):test_split_and_gate()
    def test_rate_limit(self):test_rate_limit()
    def test_entrance(self):test_entrance()
    def test_archive(self):test_archive()

if __name__=='__main__':
    test_split_and_gate();test_rate_limit();test_entrance();test_archive();print('4 tests passed')
