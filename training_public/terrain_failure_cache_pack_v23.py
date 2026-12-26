# SPDX-License-Identifier: Apache-2.0
"""Lossless state-pool packing of v23 measured transition arrays.
Every numeric row reconstructed exactly; original NPZ container metadata is
not part of the scientific data. XZ chunks bounded below 900000 bytes.
"""
import argparse,hashlib,io,json,lzma
from pathlib import Path
import numpy as np
def read_xz(p):
    with np.load(io.BytesIO(lzma.decompress(Path(p).read_bytes())),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def chunks(out,prefix,a):
    records=[];n=len(next(iter(a.values())))
    def add(lo,hi):
        buf=io.BytesIO();np.savez(buf,**{k:x[lo:hi] for k,x in a.items()});b=lzma.compress(buf.getvalue(),preset=6)
        if len(b)>=900000:
            mid=(lo+hi)//2;assert lo<mid<hi;add(lo,mid);add(mid,hi);return
        p=out/f'{prefix}_{len(records):02d}.npz.xz';p.write_bytes(b);records.append(dict(file=p.name,start=lo,end=hi,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    for lo in range(0,n,800):add(lo,min(n,lo+800))
    return records
def load_group(out,records):
    pieces=[]
    for q in records:
        p=out/q['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==q['sha256'];pieces.append(read_xz(p))
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
def unpack(out):
    index=json.loads((out/'index.json').read_text());s=load_group(out,index['states']);t=load_group(out,index['transitions'])
    a={k:s[k][t['state_id']] for k in index['state_fields']}
    a.update({'next_'+k:s[k][t['next_state_id']] for k in index['state_fields']})
    a.update({k:t[k] for k in index['transition_fields']})
    for k,x in a.items():assert sha(x)==index['raw_array_sha256'][k]
    return a,index
def pack(src,out):
    out.mkdir(parents=True,exist_ok=False);original=json.loads((src/'index.json').read_text());pieces=[]
    for q in original['shards']:
        p=src/q['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==q['sha256']
        with np.load(p,allow_pickle=False) as z:pieces.append({k:z[k].copy() for k in z.files})
    a={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]};state_fields=[k[5:] for k in a if k.startswith('next_')];fields=[k for k in a if k not in state_fields and not k.startswith('next_')]
    n=len(a[fields[0]]);unique={};values={k:[] for k in state_fields};ids=np.zeros((n,2),np.int32)
    for i in range(n):
        for j,pre in enumerate(('', 'next_')):
            # Include all stored measured state fields and context in identity;
            # exact-byte dedup, never rounding/quantization.
            data=[np.asarray(a[pre+k][i]) for k in state_fields]
            raw=b''.join(x.tobytes() for x in data);key=hashlib.sha256(raw).digest()
            if key not in unique:
                unique[key]=len(unique)
                for k,x in zip(state_fields,data):values[k].append(x.copy())
            else:
                ix=unique[key]
                assert all(np.array_equal(values[k][ix],x) for k,x in zip(state_fields,data))
            ids[i,j]=unique[key]
    ss={k:np.asarray(x) for k,x in values.items()};tt={k:a[k] for k in fields};tt.update(state_id=ids[:,0],next_state_id=ids[:,1])
    state_records=chunks(out,'states',ss);transition_records=chunks(out,'transitions',tt)
    dom=src/original['domain_file'];(out/'domains.npz').write_bytes(dom.read_bytes());assert sha(np.frombuffer(dom.read_bytes(),np.uint8))==original['domain_sha256']
    idx=dict(n=n,unique_states=len(unique),state_fields=state_fields,transition_fields=fields,states=state_records,transitions=transition_records,raw_array_sha256={k:sha(x) for k,x in a.items()},raw_shards=original['shards'],domain_file='domains.npz',domain_sha256=original['domain_sha256'],domains=original['domains'],source_enum=original['source_enum'],safe_label=original['safe_label'],foot_columns=original['foot_columns'])
    (out/'index.json').write_text(json.dumps(idx,indent=2))
    b,_=unpack(out);assert all(np.array_equal(a[k],b[k]) for k in a)
    print('exact arrays',n,'unique states',len(unique),'chunks',len(state_records)+len(transition_records),'bytes',sum(q['bytes'] for q in state_records+transition_records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();pack(a.source,a.output)
