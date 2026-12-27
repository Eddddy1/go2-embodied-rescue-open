# SPDX-License-Identifier: Apache-2.0
"""Isolated original 9 cm strip: compare calibrated FL frame target to v150.
All physical surfaces, source/target support classification and gates unchanged."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from training_public.terrain_entry_track_v148 import worker
from training_public.terrain_ssqp_common_v118 import DOMAINS
def main():
    p=argparse.ArgumentParser()
    for n in ("upstream","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--split",choices=("design","validation","test","certificate","certificate2"),required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--variants",nargs="+",choices=("region","fl_frame","fl_frame_z"),default=("region","fl_frame"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    first={"design":15100,"validation":15200,"test":15300,"certificate":15300,"certificate2":15350}[a.split]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,first+i*10+j,pose,v,a.out.resolve()) for i,d in enumerate(DOMAINS) for j in range(2 if a.split=="test" else 1) for pose in ("mpc_nominal","reference_default") for v in a.variants]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],r["rear_final"],r["peak_nonfoot_N"],flush=True)
            (a.out/r["all_leg_trace_file"].replace(".npz",".json.xz")).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
