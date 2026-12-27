# SPDX-License-Identifier: Apache-2.0
"""Factorial startup contact planning and measured-state initialization.

No native-state resets beyond common plant initialization.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from training_public.terrain_ssqp_common_v118 import TerminalPlan,DOMAINS,TARGETS,run_one

START_STAGE=30
ARMS={
    "old":dict(warm=False,startup=False,iters=2),
    "warm":dict(warm=True,startup=False,iters=2),
    "stance":dict(warm=False,startup=True,iters=2),
    "both":dict(warm=True,startup=True,iters=2),
    "three":dict(warm=False,startup=False,iters=3),
}
class StartupTerminalPlan(TerminalPlan):
    """Forecast initial all-contact stance before the first moving trot boundary.
    Reuses the observed physical foot centers projected onto the plane. The
    last pre-start landing stays fixed until each planned swing starts.
    """
    def __init__(self,g,d,feet,end_stage=None):
        if end_stage is None:super().__init__(g)
        else:super().__init__(g,end_stage=end_stage)
        self.startfeet={n:np.r_[d.geom_xpos[i,:2],0.] for n,i in zip(g["foot_names"],feet)}
        self.root=d.qpos[:3].copy()
        self.heading=0.
        self.original_foot=g["foot_reference"]
        self.original_foothold=g["foothold"]
        self.start_period=START_STAGE//g["GAIT_PERIOD"]
        g["landed"]={n:v.copy() for n,v in self.startfeet.items()}
        def foothold(name,period):
            if period<self.start_period:return self.startfeet[name].copy()
            return self.original_foothold(name,period)
        def foot(name,k):
            if k<START_STAGE:return self.startfeet[name].copy(),False
            return self.original_foot(name,k)
        g["foothold"]=foothold;g["foot_reference"]=foot
        self.receipt=dict(start_stage=START_STAGE,initial_foot_targets={k:v.tolist() for k,v in self.startfeet.items()},initial_base_target=self.root.tolist(),transition_count=0)
    def update(self,stage):
        super().update(stage)
        g=self.g
        if stage==START_STAGE:self.receipt["transition_count"]+=1
        for k in range(g["mpc_H"]):
            if stage+k>=START_STAGE:continue
            g["base_costs"][k].set_desired_translation(self.root)
            g["base_costs"][k].set_desired_rotation(g["rotation_z"](self.heading))
            for n in g["foot_names"]:
                cost,con=g["foot_funcs"][n][k]
                con.set_enabled(True);cost.set_enabled(True);cost.set_desired_translation(self.startfeet[n])

def worker(task):
    *base,variant=task
    r=run_one(tuple(base)+(ARMS[variant],))
    r["variant"]=variant
    return r

def tasks(a):
    # Factorial design selects only on development seeds; locked validation
    # and test never alter controller or qualification thresholds.
    if a.split=="design":
        groups=[(d,12100+i) for i,d in enumerate(DOMAINS)]
        commands=("forward","left")
        variants=("old","warm","stance","both")
    elif a.split=="validation":
        groups=[(d,12200+i) for i,d in enumerate(DOMAINS)]
        commands=tuple(TARGETS)
        variants=("old",a.candidate)
    elif a.split=="timing":
        groups=[("nominal",12280),("combined",12281)]
        commands=("forward","left")
        variants=("old",a.candidate)
    else:
        groups=[(d,12300+10*i+j) for i,d in enumerate(DOMAINS) for j in range(2)]
        commands=tuple(TARGETS);variants=("old",a.candidate)
    poses=("mpc_nominal","reference_default") if a.split!="timing" else ("reference_default",)
    return [(a.upstream.resolve(),a.cache.resolve(),a.reference.resolve(),a.split,d,s,n,"terminal_mpc",p,v) for d,s in groups for p in poses for n in commands for v in variants]

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--split",choices=["design","validation","test","timing"],required=True);p.add_argument("--candidate",choices=["warm","stance","both","three"]);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    if a.split!="design" and not a.candidate:p.error("candidate required")
    if a.split=="timing" and a.workers!=1:p.error("timing requires one worker")
    a.out.mkdir(parents=True,exist_ok=True);items=tasks(a)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=[]
        for r in pool.map(worker,items):
            print(r["split"],r["seed"],r["domain"],r["contract"]["initial_pose"],r["name"],r["variant"],r["status"],r["qualified"],r["nonconverged"],r["terminal_peak_speed"],flush=True);results.append(r)
            if len(results)%8==0 or len(results)==len(items):
                i=(len(results)-1)//8;path=a.out/f"{a.split}_{i:03d}.json.xz";path.write_bytes(lzma.compress(json.dumps(results[-(len(results)%8 or 8):],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
