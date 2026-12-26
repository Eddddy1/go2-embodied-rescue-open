# SPDX-License-Identifier: Apache-2.0
"""Lossless deduplicated archive for the native v24 course transition data."""
import argparse, hashlib, json, lzma, shutil
from pathlib import Path

def digest(b):return hashlib.sha256(b).hexdigest()
def pack(raw,out):
    out.mkdir(parents=True,exist_ok=False);index_bytes=(raw/'index.json').read_bytes();index=json.loads(index_bytes);unique={};parts=[];current=[];size=0;lookup={}
    for name,r in index.items():
        b=(raw/r['file']).read_bytes();h=digest(b);assert h==r['sha256'];unique.setdefault(h,b)
    def flush():
        nonlocal current,size
        if not current:return
        name=f'part_{len(parts):02}.bin.xz';data=b''.join(b for h,b in current);packed=lzma.compress(data,preset=6);assert len(packed)<900000
        (out/name).write_bytes(packed);parts.append({'file':name,'sha256':digest(packed),'raw_sha256':digest(data),'bytes':len(packed)})
        at=0
        for h,b in current:lookup[h]={'part':name,'offset':at,'length':len(b)};at+=len(b)
        current=[];size=0
    for h,b in unique.items():
        if size+len(b)>840000:flush()
        current.append((h,b));size+=len(b)
    flush();ind=lzma.compress(index_bytes,preset=6);assert len(ind)<900000;(out/'native_index.json.xz').write_bytes(ind)
    report={'episodes':len(index),'unique_transition_archives':len(unique),'native_index_raw_sha256':digest(index_bytes),'native_index_xz_sha256':digest(ind),'parts':parts,'lookup':lookup,'total_original_npz_bytes':sum((raw/r['file']).stat().st_size for r in index.values()),'packed_unique_npz_bytes':sum(x['bytes'] for x in parts)}
    (out/'archive_index.json').write_text(json.dumps(report,indent=2)+'\n')
    for f in ['summary.json','validation_screens.json.gz','test_screens.json.gz']:shutil.copyfile(raw/f,out/f)
    return report

def unpack(archive,out):
    out.mkdir(parents=True,exist_ok=True);a=json.loads((archive/'archive_index.json').read_text());b=(archive/'native_index.json.xz').read_bytes();assert digest(b)==a['native_index_xz_sha256'];ix=lzma.decompress(b);assert digest(ix)==a['native_index_raw_sha256'];index=json.loads(ix);blocks={}
    for p in a['parts']:
        z=(archive/p['file']).read_bytes();assert digest(z)==p['sha256'];raw=lzma.decompress(z);assert digest(raw)==p['raw_sha256'];blocks[p['file']]=raw
    for r in index.values():
        h=r['sha256'];d=a['lookup'][h];b=blocks[d['part']][d['offset']:d['offset']+d['length']];assert digest(b)==h
        (out/r['file']).write_bytes(b)
    (out/'index.json').write_bytes(ix)
    return len(index)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pack','unpack']);p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();print(pack(a.source,a.out) if a.mode=='pack' else unpack(a.source,a.out))
