# SPDX-License-Identifier: Apache-2.0
"""Lossless v25 fresh course/response archive verification and reload."""
import argparse,hashlib,io,json,lzma
from pathlib import Path
import numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def pack_fresh(raw,out):
    out.mkdir(parents=True,exist_ok=True);b=(raw/'index.json').read_bytes();j=json.loads(b);lookup={};unique={}
    for key,r in j.items():
        data=(raw/r['file']).read_bytes();assert sha(data)==r['sha256'];unique.setdefault(r['sha256'],data)
    parts=[];cur=[];n=0
    def flush():
        nonlocal cur,n
        if not cur:return
        p=out/f'courses_{len(parts):02}.bin.xz';raw=b''.join(x[1] for x in cur);z=lzma.compress(raw,preset=6);assert len(z)<900000;p.write_bytes(z)
        parts.append(dict(file=p.name,sha256=sha(z),raw_sha256=sha(raw),bytes=len(z)));at=0
        for h,x in cur:lookup[h]=dict(part=p.name,offset=at,length=len(x));at+=len(x)
        cur=[];n=0
    for h,x in unique.items():
        if n+len(x)>840000:flush()
        cur.append((h,x));n+=len(x)
    flush();z=lzma.compress(b,preset=6);assert len(z)<900000;(out/'course_index.json.xz').write_bytes(z)
    (out/'course_archive_index.json').write_text(json.dumps(dict(episodes=len(j),unique=len(unique),index_sha256=sha(z),raw_index_sha256=sha(b),parts=parts,lookup=lookup),indent=2))
def read_courses(out):
    a=json.loads((out/'course_archive_index.json').read_text());z=(out/'course_index.json.xz').read_bytes();assert sha(z)==a['index_sha256'];raw=lzma.decompress(z);assert sha(raw)==a['raw_index_sha256'];idx=json.loads(raw);blocks={}
    for q in a['parts']:
        z=(out/q['file']).read_bytes();assert sha(z)==q['sha256'];raw=lzma.decompress(z);assert sha(raw)==q['raw_sha256'];blocks[q['file']]=raw
    eps=[]
    for key,r in idx.items():
        q=a['lookup'][r['sha256']];b=blocks[q['part']][q['offset']:q['offset']+q['length']];assert sha(b)==r['sha256']
        with np.load(io.BytesIO(b),allow_pickle=False) as x:eps.append((key,r['receipt'],{k:x[k].copy() for k in x.files}))
    return eps
def read_pairs(out):
    j=json.loads((out/'pairs_index.json').read_text());blocks={}
    for q in j['parts']:
        z=(out/q['file']).read_bytes();assert sha(z)==q['sha256'];raw=lzma.decompress(z);assert sha(raw)==q['raw_sha256'];blocks[q['file']]=raw
    pp=[]
    for r in j['entries']:
        b=blocks[r['part']][r['offset']:r['offset']+r['length']];assert sha(b)==r['sha256']
        with np.load(io.BytesIO(b),allow_pickle=False) as z:
            p={k:r[k] for k in ('episode','control','leg','joint','loaded')}
            for k in ('condition','integration','reference_last','last','cmd'):p[k]=z[k].copy()
            for arm in ('minus','plus'):p[arm]={**r[arm],**{k:z[arm+'_'+k].copy() for k in ('state','action','elapsed')}}
        pp.append(p)
    return pp
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pack_fresh(a.source,a.out);print(len(read_courses(a.out)))
