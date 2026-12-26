# SPDX-License-Identifier: Apache-2.0
"""Lossless packing for native foot-diagnostic receipts, preserving source hashes."""
import argparse,gzip,hashlib,json,lzma,shutil
from pathlib import Path
def raw(rows):return (json.dumps(rows,separators=(",",":"))+"\n").encode()
def unpack_body(body):
    rows=json.loads(lzma.decompress(body))
    for row in rows:
        # Store one copy of the actual 20ms state row; the original trace
        # is reconstructed from the first seven columns of the foot report.
        r={}
        for k,v in row.items():
            if k=="foot_samples":r["second_trace"]=[x[:7] for x in v]
            r[k]=v
        row.clear();row.update(r)
        # Preserve original field ordering from the source entry.
        if "diagnostic_sha256" in row:
            r={}
            for k,v in row.items():
                if k=="foot_samples":continue
                if k=="second_trace":continue
                r[k]=v
                if k=="choices":r["second_trace"]=row["second_trace"];r["foot_samples"]=row["foot_samples"]
            row.clear();row.update(r)
    return rows
def pack(source,out):
    out.mkdir(parents=True,exist_ok=False);index={}
    for f in sorted(source.glob("*.json.gz")):
        source_raw=gzip.decompress(f.read_bytes());rows=json.loads(source_raw);name=f.name.removesuffix(".json.gz")
        for r in rows:
            assert r["second_trace"]==[x[:7] for x in r["foot_samples"]]
            del r["second_trace"]
        # One shard per <= 700k target. If needed, partition on episode
        # boundary and preserve complete ordered raw source bytes.
        queue=[rows];parts=[]
        while queue:
            rr=queue.pop(0);body=lzma.compress(raw(rr),preset=6)
            if len(body)>700000 and len(rr)>1:
                m=len(rr)//2;queue=[rr[:m],rr[m:]]+queue;continue
            if len(body)>900000:raise ValueError("single episode larger than blob budget")
            file=f"{name}_{len(parts)}.json.xz";(out/file).write_bytes(body)
            parts.append({"file":file,"sha256":hashlib.sha256(body).hexdigest(),"n":len(rr)})
        index[name]={"parts":parts,"source_sha256":hashlib.sha256(source_raw).hexdigest()}
        print(name,sum((out/x["file"]).stat().st_size for x in parts),flush=True)
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n")
    shutil.copyfile(source/"summary.json",out/"summary.json")
    for name in index:
        assert raw(read(out,name))==gzip.decompress((source/f"{name}.json.gz").read_bytes())
def read(out,name):
    index=json.loads((out/"index.json").read_text())[name];rows=[]
    for p in index["parts"]:
        b=(out/p["file"]).read_bytes();assert hashlib.sha256(b).hexdigest()==p["sha256"]
        rr=unpack_body(b);assert len(rr)==p["n"];rows+=rr
    assert hashlib.sha256(raw(rows)).hexdigest()==index["source_sha256"]
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();pack(a.source,a.output)
