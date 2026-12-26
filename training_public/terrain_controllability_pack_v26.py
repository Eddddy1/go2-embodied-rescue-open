# SPDX-License-Identifier: Apache-2.0
"""Lossless deterministic packing of actual v26 pair NPZ bytes and per-member SHA."""
import argparse,hashlib,json,lzma,zipfile
from pathlib import Path
import io,numpy as np
def pack(src,out):
    out.mkdir(parents=True,exist_ok=True);entries=[];files=sorted((src/"pairs").glob("*.npz"));chunks=[];current=[];size=0
    for p in files:
        n=p.stat().st_size
        if n>=850000:raise ValueError("single native pair too large")
        if current and size+n>820000:chunks.append(current);current=[];size=0
        current.append(p);size+=n
    if current:chunks.append(current)
    for i,chunk in enumerate(chunks):
        shard=out/f"pairs_{i:02}.zip";members=[]
        with zipfile.ZipFile(shard,"w",compression=zipfile.ZIP_STORED) as z:
            for p in chunk:
                raw=p.read_bytes();zi=zipfile.ZipInfo(p.name,date_time=(1980,1,1,0,0,0));z.writestr(zi,raw)
                with np.load(io.BytesIO(raw),allow_pickle=False) as x:n=len(x["teacher"])
                members.append({"file":p.name,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"rows":n})
        assert shard.stat().st_size<900000;entries.append({"file":shard.name,"sha256":hashlib.sha256(shard.read_bytes()).hexdigest(),"bytes":shard.stat().st_size,"members":members})
    idx={"scope":"lossless original numeric native paired future NPZ bytes, per member checksums; snapshots in arm training split reports","pairs":len(files),"rows":sum(m["rows"] for e in entries for m in e["members"]),"shards":entries}
    (out/"index.json").write_text(json.dumps(idx,indent=2)+"\n")
    return idx
def read_pair(out,name):
    idx=json.loads((out/"index.json").read_text())
    for shard in idx["shards"]:
        for member in shard["members"]:
            if member["file"]!=name:continue
            p=out/shard["file"]
            if hashlib.sha256(p.read_bytes()).hexdigest()!=shard["sha256"]:raise ValueError("bad pair shard hash")
            with zipfile.ZipFile(p) as z:raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=member["sha256"]:raise ValueError("bad member hash")
            return raw
    raise KeyError(name)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();idx=pack(a.source,a.output);print({k:idx[k] for k in ("pairs","rows")},len(idx["shards"]))
