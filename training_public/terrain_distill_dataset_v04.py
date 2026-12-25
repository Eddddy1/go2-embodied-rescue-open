# SPDX-License-Identifier: Apache-2.0
"""Lossless split/join of simulated teacher-supervised numeric terrain trajectories."""
import argparse
from pathlib import Path
import numpy as np

def read(path):
    with np.load(path,allow_pickle=False) as z:
        x,y,lengths=(z[k] for k in ("x","y","lengths"))
    if x.ndim!=2 or x.shape[1]!=235 or y.shape!=(len(x),12) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("bad arrays")
    if lengths.ndim!=1 or not np.issubdtype(lengths.dtype,np.integer) or np.any(lengths<=0) or lengths.sum()!=len(x):raise ValueError("bad lengths")
    idx=np.r_[0,np.cumsum(lengths)];return [(x[a:b],y[a:b]) for a,b in zip(idx[:-1],idx[1:])]
def write(path,eps):
    np.savez_compressed(path,x=np.concatenate([x for x,y in eps]),y=np.concatenate([y for x,y in eps]),lengths=np.array([len(x) for x,y in eps],np.int32))
def split(path,out,n):
    if n<1:raise ValueError("positive shard size")
    e=read(path);out.mkdir(parents=True,exist_ok=False)
    for i in range(0,len(e),n):write(out/f"part_{i//n:03d}.npz",e[i:i+n])
def join(path,out):
    files=sorted(path.glob("part_*.npz"))
    if not files or out.exists():raise ValueError("missing parts or target exists")
    out.parent.mkdir(parents=True,exist_ok=True);write(out,[e for f in files for e in read(f)])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["split","join"]);p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--episodes-per-shard",type=int,default=4)
    a=p.parse_args()
    if a.mode=="split":split(a.input,a.output,a.episodes_per_shard)
    else:join(a.input,a.output)
