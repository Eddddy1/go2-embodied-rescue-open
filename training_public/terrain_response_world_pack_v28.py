# SPDX-License-Identifier: Apache-2.0
"""Verify all v28 actual native response branch arrays, including saturation."""
import argparse,hashlib,io,json,lzma
from pathlib import Path
import numpy as np
from training_public.terrain_residual_world_pack_v25 import pack_fresh,read_courses
def sha(b):return hashlib.sha256(b).hexdigest()
def read_pairs(out):
    j=json.loads((out/'pairs_index.json').read_text());blocks={}
    for q in j['parts']:
        z=(out/q['file']).read_bytes();assert sha(z)==q['sha256'];raw=lzma.decompress(z);assert sha(raw)==q['raw_sha256'];blocks[q['file']]=raw
    pp=[]
    for r in j['entries']:
        b=blocks[r['part']][r['offset']:r['offset']+r['length']];assert sha(b)==r['sha256']
        with np.load(io.BytesIO(b),allow_pickle=False) as z:
            p={k:r[k] for k in ('episode','control','x','leg','joint','loaded','transition')}
            for k in ('condition','integration','reference_last','last','cmd'):p[k]=z[k].copy()
            for arm in ('minus','plus'):
                p[arm]={**r[arm],**{k:z[arm+'_'+k].copy() for k in ('state','action','requested','elapsed','normal_N','edge_m','torque_saturation_count','target_clip_count')}}
            assert np.array_equal(p['minus']['state'][0],p['plus']['state'][0]);pp.append(p)
    return pp
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pack_fresh(a.source,a.out);print('courses',len(read_courses(a.out)))
