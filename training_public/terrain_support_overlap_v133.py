# SPDX-License-Identifier: Apache-2.0
"""Bounded, contact-confirmed local first-strip support transfer experiment.
The physical clock and end stage do not move. The audited event is the FL
trailing-edge descent near stage 170, not a general contact estimator.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_strip_v127 import StripPlan,swing_ref,H,DOMAINS,run_one
from training_public.terrain_leg_clearance_v130 import RESERVE

BOUNDARY=170
DELAY=3
VARIANTS=("fixed","overlap","confirmed","bridge","bridge_confirmed")

def phase_reference(k,boundary,release,period):
    if not boundary<=k<boundary+period:return None
    return None if k<release else (k-release)/(boundary+period-release)

class OverlapPlan(StripPlan):
    def __init__(self,g,d,feet,arm,exit_x,mode):
        super().__init__(g,d,feet,arm,exit_x)
        self.mode=mode;self.release=BOUNDARY+DELAY;self.foot_margin=None
        self.previous=g["SWING_PAIRS"][(BOUNDARY//g["GAIT_PERIOD"]-1)%2]
        self.next=g["SWING_PAIRS"][(BOUNDARY//g["GAIT_PERIOD"])%2]
        assert "FL_foot" in self.previous and g["GAIT_PERIOD"]==10
        self.streak=np.zeros(4,dtype=int);self.receipts=[];self.rejected=False
        self.actual_release=None;self.min_margin=None
        original=g["foot_reference"]
        def foot(name,k):
            if not BOUNDARY<=k<BOUNDARY+g["GAIT_PERIOD"]:return original(name,k)
            period=BOUNDARY//g["GAIT_PERIOD"];hold=g["foothold"]
            if k<self.release:
                # The outgoing pair remains planned in stance. For swing-only
                # overlap the incoming pair keeps descending without a
                # contact constraint. Bridge announces incoming stance at
                # the original boundary, not measured contact; measured
                # confirmation gates departure of the outgoing pair only.
                return hold(name,period-1 if name in self.previous else period-2),name in self.previous and not self.mode.startswith("bridge")
            if name in self.previous:return hold(name,period-1),False
            phase=phase_reference(k,BOUNDARY,self.release,g["GAIT_PERIOD"])
            return swing_ref(hold(name,period-2),hold(name,period),phase,g["step_height"]),True
        g["foot_reference"]=foot
    def observe(self,stage,ground,top,margin,foot_margin=None):
        if not BOUNDARY-5<=stage<=BOUNDARY+DELAY:return
        g=self.g;period=BOUNDARY//g["GAIT_PERIOD"]
        seen=[]
        for j,n in enumerate(g["foot_names"]):
            if n not in self.previous:continue
            p=g["foothold"](n,period-1)
            seen.append((j,(top[j] if p[2]>H/2 else ground[j])>1.))
        for j,s in seen:self.streak[j]=self.streak[j]+1 if s else 0
        self.min_margin=margin;self.foot_margin=foot_margin
    def update(self,stage):
        if BOUNDARY<=stage<=BOUNDARY+DELAY and self.actual_release is None:
            idx=[self.g["foot_names"].index(n) for n in self.previous]
            support=bool(all(self.streak[j]>=3 for j in idx))
            clearance=self.min_margin is not None and self.min_margin>=RESERVE
            if self.mode.startswith("bridge"):clearance=clearance and self.foot_margin is not None and self.foot_margin>=RESERVE
            if self.mode.endswith("confirmed") and support and clearance:
                self.release=stage;self.actual_release=stage
            elif stage==BOUNDARY+DELAY:
                if self.mode.endswith("confirmed"):self.rejected=True
                else:self.actual_release=stage
            self.receipts.append(dict(stage=stage,streak=self.streak.tolist(),support=support,
               actual_nonfoot_margin_m=self.min_margin,actual_foot_margin_m=self.foot_margin,clearance=clearance,
               scheduled_release=self.release,actual_release=self.actual_release,rejected=self.rejected))
        super().update(stage)

def worker(t):
    *base,variant=t
    opt={"exit_x":1.342,"record_geom":True,"record_support":True}
    if variant!="fixed":opt["overlap_mode"]=variant
    r=run_one(tuple(base)+(opt,));r["variant"]=variant;return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=("design","validation","test"),required=True);ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS[:3]));a=ap.parse_args()
    first={"design":13300,"validation":13400,"test":13500}[a.split]
    groups=[(d,first+10*i+j) for i,d in enumerate(DOMAINS) for j in range(2 if a.split=="test" else 1)]
    items=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,"oracle_region",v) for d,s in groups for p in ("mpc_nominal","reference_default") for v in a.variants]
    a.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=[]
        for r in pool.map(worker,items):
            print(r["split"],r["domain"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],min((q["min_nonfoot_m"] for q in r["geometry_trace"]),default=None),r.get("overlap_receipts"),flush=True);rr.append(r)
            if len(rr)%2==0 or len(rr)==len(items):
                n=len(rr)%2 or 2
                (a.out/f"{a.split}_{(len(rr)-1)//2:03d}.json.xz").write_bytes(lzma.compress(json.dumps(rr[-n:],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
