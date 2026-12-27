# SPDX-License-Identifier: Apache-2.0
"""Isolated translated 9 cm original second-strip shape, exact known geometry.
This is not a reproduction of the whole original course or real deployment.
"""
import argparse,json,lzma
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hashlib import sha256
import training_public.terrain_ssqp_strip_v127 as strip
import training_public.terrain_event_transfer_v140 as event
from training_public.terrain_ssqp_common_v118 import SCENE,DOMAINS
from training_public.terrain_all_leg_receipts_v139 import analyze

NINE=(1.,0.,.22,1.2,.09)

@contextmanager
def fixture(spec):
    cx,cy,hx,hy,h=spec
    old={k:getattr(strip,k) for k in ("STRIP_SPEC","STRIP_SCENE","X0","X1","H","Y")}
    old_event={k:getattr(event,k) for k in ("X1","H")}
    strip.STRIP_SPEC=tuple(spec);strip.X0=cx-hx;strip.X1=cx+hx;strip.H=h;strip.Y=hy
    strip.STRIP_SCENE=SCENE.replace("</worldbody>",f'<geom name="terrain_0" type="box" pos="{cx} {cy} {h/2}" size="{hx} {hy} {h/2}" friction=".9 .01 .001" group="5"/></worldbody>')
    event.X1=strip.X1;event.H=h
    try:yield
    finally:
        for k,v in old.items():setattr(strip,k,v)
        for k,v in old_event.items():setattr(event,k,v)

def worker(t):
    up,cache,domain,seed,pose,variant,out=t
    # Geometry-relative candidate only: translate previous physical
    # target's far-edge offset of 112 mm to new far edge x1.22.
    # No claim of reachability for the taller geometry.
    exit_x=round((NINE[0]+NINE[2])+(1.342-1.23),6)
    opt=dict(exit_x=exit_x,record_all_geometry=True,record_support=True,record_geom=False,capture_end_state=True)
    if variant=="sweep_resolved":opt.update(event_transfer=variant,contact_resolve=True)
    with fixture(NINE):
        r=strip.run_one((up,cache,"height",domain,seed,pose,"oracle_region",opt))
    r["variant"]=variant
    cap=r.pop("all_leg_trace");z=cap["raw_aabb"];raw=z[...,0];b=z[...,1];dist=np.where(b>0,b,raw)
    idx=cap["foot_idx"];masked=dist.copy()
    for j in range(4):masked[:,j,idx[j]]=np.inf
    mi=masked.argmin(axis=2);n=len(z);witness=np.empty((n,4,2,2),np.float64)
    for j in range(4):
        witness[:,j,0]=z[np.arange(n),j,mi[:,j]]
        witness[:,j,1]=z[:,j,idx[j]]
    stem=f"height_{seed}_{pose}_{variant}"
    np.savez_compressed(out/(stem+".npz"),raw_aabb=witness,foot_idx=np.ones(4,dtype=np.int32),nonfoot_geom_idx=mi.astype(np.int8),
        full_original_foot_idx=idx,query_count=np.asarray(dist.size,dtype=np.int64),
        native_zero_count=np.asarray(np.sum((raw==0)&(b>0)),dtype=np.int64),original_raw_sha=np.asarray(sha256(z.tobytes()).hexdigest()),
        loads=cap["loads"],feet=cap["feet"],steps=cap["steps"])
    r["all_leg_trace_file"]=stem+".npz";r["all_leg_trace_meta"]={k:cap[k] for k in ("labels","plans")}
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--workers",type=int,default=4);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[(a.upstream.resolve(),a.cache.resolve(),d,14700+i,"reference_default",v,a.out.resolve()) for i,d in enumerate(DOMAINS) for v in ("oracle_region","sweep_resolved")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["domain"],r["variant"],r["status"],r["qualified"],r["steps"],r["rear_final"],r["peak_nonfoot_N"],
                r.get("stop_receipt"),flush=True)
            (a.out/(r["all_leg_trace_file"].replace(".npz",".json.xz"))).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
    aa=[]
    for p in sorted(a.out.glob("height*.json.xz")):
        r=json.loads(lzma.decompress(p.read_bytes()));q=analyze(a.out,r)
        q.update(contract=r["contract"],peak_nonfoot_N=r["peak_nonfoot_N"],rear_final=r["rear_final"],stop_receipt=r["stop_receipt"])
        aa.append(q)
    (a.out/"height_summary.json").write_text(json.dumps(aa,indent=2)+"\n")
if __name__=="__main__":main()
