import unittest
import gzip,json
from training_public import terrain_support_transfer_v16 as t
def test_disjoint_and_outcomes():
    s=[i for a in t.SPLITS.values() for i in a]
    assert len(s)==len(set(s)) and not set(s).intersection(i for a in t.v.SPLITS.values() for i in a)
    p=t.ROOT/'evidence/terrain_support_transfer_v16.json.gz'
    assert p.exists(), 'missing exact native receipt'
    if p.exists():
        j=json.load(gzip.open(p,'rt'));assert not j['qualified']
        for split in ('validation','test'):
            a=j[split]['original']['trials'];b=j[split]['transfer']['trials']
            assert all(x['seed']==y['seed'] and x['onset']==y['onset'] and (not x['onset'] or x['onset_sha256']==y['onset_sha256']) for x,y in zip(a,b))
class SupportTransferV16Tests(unittest.TestCase):
    def test_disjoint_and_outcomes(self):test_disjoint_and_outcomes()
if __name__=='__main__':
    test_disjoint_and_outcomes();print('supplemental transfer test passed')
