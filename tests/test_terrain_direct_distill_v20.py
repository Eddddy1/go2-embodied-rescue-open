import unittest
import json,lzma,hashlib
import numpy as np
from training_public import terrain_direct_distill_v20 as d
from training_public import terrain_direct_gait_v20 as v

def test_fresh_seeds_and_actor():
    ss=[i for k,a in d.SEEDS.items() for g in (a if k!='bc' else [a]) for i in g]
    assert len(ss)==len(set(ss))
    assert not set(ss).intersection(i for a in v.SEEDS.values() for g in a for i in g)
    f=d.load_actor(d.ROOT/'models/terrain_direct_distill_v20.npz')
    assert f(np.zeros(d.DIM)).shape==(12,)
def test_lossless_receipts():
    root=d.ROOT/'evidence';idx=json.loads((root/'terrain_direct_distill_v20_index.json').read_text());parts={}
    for p in idx['parts']:
        b=(root/p['file']).read_bytes();assert len(b)<900000 and hashlib.sha256(b).hexdigest()==p['sha256'];parts[p['part']]=json.loads(lzma.decompress(b))
    j={**parts['training'],'validation':parts['validation'],'test':parts['test']};j={k:j[k] for k in idx['top_level_keys']}
    assert hashlib.sha256(json.dumps(j).encode()).hexdigest()==idx['raw_sha256']
    assert j['steps']==9216 and j['BC']['labels']==2803 and not j['qualified']
    rows=[r for sp in ('validation','test') for q in j[sp].values() for arm in ('teacher','BC','learned') for r in q[arm]['trials']]
    assert len(rows)==180 and all(r['audited_native_substeps']==r['total_native_substeps'] and r['max_normal_force_N']<=10000 and not r['warning_count'] for r in rows)
    return j
def test_teacher_label_shards():
    j=test_lossless_receipts();root=d.ROOT/'evidence';idx=json.loads((root/'terrain_direct_distill_labels_index_v20.json').read_text());total=0
    for name,p in idx.items():
        b=(root/name).read_bytes();assert hashlib.sha256(b).hexdigest()==p['sha256'] and len(b)<900000
        with np.load(root/name,allow_pickle=False) as z:
            for s in p['seeds']:assert hashlib.sha256(z['x'][z['seed']==s].tobytes()+z['action'][z['seed']==s].tobytes()).hexdigest()==j['BC']['per_seed_hashes'][str(s)]
            total+=len(z['seed'])
    assert total==2803
class DirectDistillV20Tests(unittest.TestCase):
    def test_fresh_seeds_and_actor(self):test_fresh_seeds_and_actor()
    def test_lossless_receipts(self):test_lossless_receipts()
    def test_teacher_label_shards(self):test_teacher_label_shards()

if __name__=='__main__':
    test_fresh_seeds_and_actor();test_lossless_receipts();test_teacher_label_shards();print('3 tests passed')
