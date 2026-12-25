# SPDX-License-Identifier: Apache-2.0
"""Split/join project-generated float32 native trajectory arrays without loss."""
import argparse
from pathlib import Path
from training_public.nav_v02 import archive, restore

def split(infile,out,episodes_per_shard):
    if episodes_per_shard<1:raise ValueError("positive shard length")
    data=restore(infile);out.mkdir(parents=True,exist_ok=False)
    for i in range(0,len(data),episodes_per_shard):archive(out/f"part_{i//episodes_per_shard:03d}.npz",data[i:i+episodes_per_shard])
def join(indir,out):
    paths=sorted(indir.glob("part_*.npz"))
    if not paths:raise ValueError("no shards")
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    archive(out,[ep for path in paths for ep in restore(path)])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("split");a.add_argument("--input",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--episodes-per-shard",type=int,default=8)
    a=s.add_parser("join");a.add_argument("--input",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="split":split(a.input,a.output,a.episodes_per_shard)
    else:join(a.input,a.output)
