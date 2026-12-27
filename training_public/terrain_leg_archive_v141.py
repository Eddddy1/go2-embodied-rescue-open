# SPDX-License-Identifier: Apache-2.0
"""Lossless full audit storage; compact minimum witnesses for later runs."""
import argparse,hashlib,json,lzma
from pathlib import Path
import numpy as np

def compact(p):
    for f in sorted(p.glob("*.npz")):
        a=np.load(f)
        if "query_count" in a.files or "full_file" in a.files:continue
        raw=a["raw_aabb"]
        if f.name.startswith("audit_"):
            # Keep every native raw and positive-AABB query for the audit.
            # Separate compressed raw tensor to avoid giant Git blobs.
            rawname=f.with_suffix(".raw.xz").name
            (p/rawname).write_bytes(lzma.compress(raw.tobytes(),preset=3))
            vals={k:a[k] for k in a.files if k!="raw_aabb"}
            vals["full_file"]=np.asarray(rawname)
            vals["full_shape"]=np.asarray(raw.shape,dtype=np.int32)
        else:
            # Every geometry was queried at every native step. Preserve
            # exact raw+bound for both the nonfoot minimizer and the foot
            # at each step, and the original geom index of the minimizer.
            # Non-minimizing raw values are intentionally not published
            # in these subsequent cohorts, as documented.
            d=np.where(raw[...,1]>0,raw[...,1],raw[...,0]);idx=a["foot_idx"]
            masked=d.copy()
            for j in range(4):masked[:,j,idx[j]]=np.inf
            mi=masked.argmin(axis=2)
            n=len(raw);witness=np.empty((n,4,2,2),np.float64)
            for j in range(4):
                witness[:,j,0]=raw[np.arange(n),j,mi[:,j]]
                witness[:,j,1]=raw[:,j,idx[j]]
            vals={k:a[k] for k in a.files if k not in ("raw_aabb","foot_idx")}
            vals.update(raw_aabb=witness,foot_idx=np.ones(4,dtype=np.int32),nonfoot_geom_idx=mi.astype(np.int8),
                full_original_foot_idx=idx,query_count=np.asarray(d.size,dtype=np.int64),
                native_zero_count=np.asarray(np.sum((raw[...,0]==0)&(raw[...,1]>0)),dtype=np.int64),
                original_raw_sha=np.asarray(hashlib.sha256(raw.tobytes()).hexdigest()))
        a.close()
        tmp=f.with_suffix(".tmp.npz");np.savez_compressed(tmp,**vals);tmp.replace(f)

def load(p,f):
    a=np.load(p/f)
    if "full_file" in a.files:
        raw=np.frombuffer(lzma.decompress((p/str(a["full_file"])).read_bytes()),dtype=np.float64).reshape(a["full_shape"])
        return a,raw
    return a,a["raw_aabb"]

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    compact(a.evidence)
