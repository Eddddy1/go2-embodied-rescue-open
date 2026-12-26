# SPDX-License-Identifier: Apache-2.0
"""Measured cap-crossing chronology on frozen holdouts; not used for selection."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DECIMATION,make_model
from training_public import terrain_peak_phase_v10 as p
from training_public.terrain_peak_recovery_v09 import states
LAST=None
class ChronologyRig(p.PeakRig):
    def start_peak(self):
        super().start_peak();global LAST;LAST=self
        self.crossing=None;self.upright_time=None;self.initial_speed=float(np.linalg.norm(self.d.qvel[:3]));self.initial_angular=float(np.linalg.norm(self.d.qvel[3:6]));self.initial_up=float(self.d.xmat[self.base,8])
    def advance(self,target,kp=25.,kd=.5,wrench=None):
        self.d.xfrc_applied[:]=0.
        if wrench is not None:self.d.xfrc_applied[self.base]=wrench
        for _ in range(DECIMATION):
            tau=kp*(target-self.d.qpos[self.qa])-kd*self.d.qvel[self.va]
            self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            shift=float(np.linalg.norm(self.d.qpos[:2]-self.origin));self.peak=max(self.peak,shift)
            t=self.physics_steps*self.m.opt.timestep
            if self.crossing is None and shift>.65:self.crossing=float(t)
            if self.upright_time is None and self.d.xmat[self.base,8]>.94:self.upright_time=float(t)
def main():
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--group",required=True);a.add_argument("--checkpoint",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--cache",type=Path,default=ROOT/".asset_cache");z=a.parse_args()
    cache=ensure_assets(z.cache);rows,_=states(z.data,z.group);p.init(cache,rows);p.PeakRig=ChronologyRig
    params=np.load(z.checkpoint,allow_pickle=False)["params"];out={}
    for arm in ("v06","candidate"):
        rr=[]
        for r,s in rows:
            if r["status"]!="DYNAMIC_FALL" or r["direction"]!=-1:continue
            result=p.rollout(p.MODELS[r["terrain"]],s,p.P,p.M,params if arm=="candidate" else None)
            rr.append({"seed":r["seed"],"terrain":r["terrain"],"first_peak_crossing_s":LAST.crossing,"first_upright_s":LAST.upright_time,
                "initial_speed_mps":LAST.initial_speed,"initial_angular_rad_s":LAST.initial_angular,"initial_upright":LAST.initial_up,
                "peak_m":result["max_displacement_m"],"peak_success":result["peak_success"],"terminal_success":result["terminal_success"]})
        out[arm]=rr
    z.output.write_text(json.dumps({"scope":"post-test frozen chronology only; no parameter selection","rows":out},indent=2)+"\n")
if __name__=="__main__":main()
