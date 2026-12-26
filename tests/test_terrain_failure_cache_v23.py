# SPDX-License-Identifier: Apache-2.0
import unittest
import gzip,json
from pathlib import Path
import numpy as np
from training_public import terrain_failure_cache_v23 as v
from training_public.terrain_failure_cache_pack_v23 import unpack

def test_split_and_models():
    seeds=[s for r in v.TRAIN for s in r]+v.VAL+v.TEST
    assert len(seeds)==len(set(seeds))
    for arm in v.ARMS:
        actor=v.load_actor(v.ROOT/f'models/terrain_failure_{arm}_v23.npz')
        assert actor(np.zeros(v.DIM)).shape==(12,)

def test_exact_packed_data_and_branch_restore():
    a,idx=unpack(v.ROOT/'evidence/terrain_failure_cache_data_v23')
    assert len(a['obs'])==5608 and len(a['next_obs'])==5608
    assert len(a['qpos'][0])==19 and len(a['qvel'][0])==18 and len(a['integration'][0])==170
    assert int(np.sum(a['safe_label'],dtype=np.int64))==1096 and np.all(a['safe_label'][a['source']==0]==0)
    assert int(np.sum(a['native_substeps'],dtype=np.int64))==56080
    assert all(q['bytes']<900000 for q in idx['states']+idx['transitions'])
    lookup={(int(a['domain_id'][i]),int(a['control'][i])):i for i in np.flatnonzero(a['source']==0)}
    first={}
    for i in np.flatnonzero(a['source']==1):
        key=(int(a['arm'][i]),int(a['round'][i]),int(a['branch'][i]))
        if key not in first:first[key]=i
    assert len(first)==160
    for i in first.values():
        j=lookup[(int(a['domain_id'][i]),int(a['control'][i]))]
        for k in ('integration','qpos','qvel','reference_last','last','cmd','phase','prev_action'):
            assert np.array_equal(a[k][i],a[k][j])
    # Contact force/ray/proprio features are derived after mj_forward; not
    # asserted equal at branch restoration, unlike actual integration state.

def test_locked_receipts():
    j=json.load(gzip.open(v.ROOT/'evidence/terrain_failure_cache_v23.json.gz','rt'))
    assert not j['qualified'] and not j['validation_gate'] and not j['test_gate']
    assert all(q['branch_attempts']==v.BUDGET for r in j['arms'].values() for q in r)
    assert j['arms']['uniform'][0]['rollout_cases']==j['arms']['thompson'][0]['rollout_cases']
    assert sum(q['accepted'] for q in j['arms']['uniform'])==61
    assert sum(q['accepted'] for q in j['arms']['thompson'])==76
    for split in ('validation','test'):
        assert all(not r['success'] for q in j[split].values() for r in q['trials'])
        assert all(r['warning_count']==0 for q in j[split].values() for r in q['trials'])
class FailureCacheTests(unittest.TestCase):
    def test_split_and_models(self):test_split_and_models()
    def test_exact_packed_data_and_branch_restore(self):test_exact_packed_data_and_branch_restore()
    def test_locked_receipts(self):test_locked_receipts()

if __name__=='__main__':unittest.main()
