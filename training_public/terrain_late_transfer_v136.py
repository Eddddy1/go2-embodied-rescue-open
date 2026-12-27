# SPDX-License-Identifier: Apache-2.0
"""Phase-confirmed late support transfer over the original 5 cm strip.

Incoming planned contact and outgoing departure are independent events.
This is an event-specific offline simulation probe, not a hardware controller.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from training_public.terrain_ssqp_strip_v127 import StripPlan,swing_ref,H,DOMAINS,run_one
from training_public.terrain_support_overlap_v133 import BOUNDARY,phase_reference
from training_public.terrain_leg_clearance_v130 import RESERVE

TOUCHDOWN=173
DEADLINE=175
TRACE_END=179
VARIANTS=("overlap","late_fixed","late_confirmed","bridge_confirmed")
# Separate extrapolation, not part of the original four-domain qualification.
STRESS_DOMAINS={"stress_friction":(.50,1.),"stress_mass":(1.,1.25),"stress_combined":(.50,1.25)}

def transfer_phase(name,k,period,incoming,touchdown,release):
    """Return phase/stance code only for the modified gait period."""
    if not BOUNDARY<=k<BOUNDARY+period:return None
    if name in incoming:return "incoming_swing" if k<touchdown else "incoming_stance"
    if k<release:return "outgoing_stance"
    return "outgoing_swing"

class LateTransferPlan(StripPlan):
    def __init__(self,g,d,feet,arm,exit_x,mode):
        super().__init__(g,d,feet,arm,exit_x)
        self.mode=mode;self.release=DEADLINE
        self.previous=g["SWING_PAIRS"][(BOUNDARY//g["GAIT_PERIOD"]-1)%2]
        self.outgoing=g["SWING_PAIRS"][(BOUNDARY//g["GAIT_PERIOD"])%2]
        assert "FL_foot" in self.previous and "RR_foot" in self.previous and g["GAIT_PERIOD"]==10
        self.streak=np.zeros(4,dtype=int);self.receipts=[];self.rejected=False
        self.actual_release=None;self.current_margin=None;self.foot_margin=None
        self.prefix_min=None;self.touchdown_stage=TOUCHDOWN
        original=g["foot_reference"]
        def foot(name,k):
            code=transfer_phase(name,k,g["GAIT_PERIOD"],self.previous,self.touchdown_stage,self.release)
            if code is None:return original(name,k)
            period=BOUNDARY//g["GAIT_PERIOD"];hold=g["foothold"]
            if code=="incoming_swing":return hold(name,period-1),True
            if code=="incoming_stance":return hold(name,period-1),False
            if code=="outgoing_stance":return hold(name,period-2),False
            phase=phase_reference(k,BOUNDARY,self.release,g["GAIT_PERIOD"])
            return swing_ref(hold(name,period-2),hold(name,period),phase,g["step_height"]),True
        g["foot_reference"]=foot

    def observe(self,stage,ground,top,margin,foot_margin=None):
        if not BOUNDARY-4<=stage<=TRACE_END:return
        g=self.g;period=BOUNDARY//g["GAIT_PERIOD"]
        for j,n in enumerate(g["foot_names"]):
            if n not in self.previous:continue
            p=g["foothold"](n,period-1)
            s=(top[j] if p[2]>H/2 else ground[j])>1.
            self.streak[j]=self.streak[j]+1 if s else 0
        self.current_margin=margin;self.foot_margin=foot_margin
        if foot_margin is not None:
            now=min(margin,foot_margin)
            self.prefix_min=now if self.prefix_min is None else min(now,self.prefix_min)

    def update(self,stage):
        if BOUNDARY<=stage<=DEADLINE and self.actual_release is None:
            idx=[self.g["foot_names"].index(n) for n in self.previous]
            support=bool(all(self.streak[j]>=3 for j in idx))
            clearance=bool(self.prefix_min is not None and self.prefix_min>=RESERVE)
            # A physically observed early contact does not advance the
            # intended touchdown event. Permit departure only at 174/175.
            if stage>self.touchdown_stage:
                if self.mode=="late_confirmed" and support and clearance:
                    self.release=stage;self.actual_release=stage
                elif stage==DEADLINE:
                    if self.mode=="late_confirmed":self.rejected=True
                    else:self.actual_release=stage
            self.receipts.append(dict(stage=stage,streak=self.streak.tolist(),support=support,
                actual_nonfoot_margin_m=self.current_margin,actual_foot_margin_m=self.foot_margin,
                prefix_min_margin_m=self.prefix_min,clearance=clearance,touchdown_stage=self.touchdown_stage,
                scheduled_release=self.release,actual_release=self.actual_release,rejected=self.rejected))
        super().update(stage)

def worker(t):
    *base,variant=t
    if base[3] in STRESS_DOMAINS:DOMAINS[base[3]]=STRESS_DOMAINS[base[3]]
    opt={"exit_x":1.342,"record_geom":True,"record_support":True,"geometry_end":TRACE_END}
    if variant.startswith("late_"):opt["late_transfer"]=variant
    else:opt["overlap_mode"]=variant
    r=run_one(tuple(base)+(opt,));r["variant"]=variant;return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=("design","validation","test","stress"),required=True);ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS[:3]));a=ap.parse_args()
    first={"design":13600,"validation":13700,"test":13800,"stress":13880}[a.split]
    domains=STRESS_DOMAINS if a.split=="stress" else DOMAINS
    groups=[(d,first+10*i+j) for i,d in enumerate(domains) for j in range(2 if a.split=="test" else 1)]
    items=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,"oracle_region",v) for d,s in groups for p in ("mpc_nominal","reference_default") for v in a.variants]
    a.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=[]
        for r in pool.map(worker,items):
            print(r["split"],r["domain"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],min((min(q["min_nonfoot_m"],q["min_foot_m"]) for q in r["geometry_trace"]),default=None),r.get("overlap_receipts"),flush=True);rr.append(r)
            if len(rr)%2==0 or len(rr)==len(items):
                n=len(rr)%2 or 2
                (a.out/f"{a.split}_{(len(rr)-1)//2:03d}.json.xz").write_bytes(lzma.compress(json.dumps(rr[-n:],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
