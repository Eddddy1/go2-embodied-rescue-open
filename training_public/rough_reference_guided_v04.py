# SPDX-License-Identifier: Apache-2.0
"""Follow-up cross-engine reference diagnostic with a shared world-to-body course follower.
First mapping screen failed flat strict corridor despite forward progress.
This is a distinct command protocol; not directly comparable to older v0.3 tests.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MultiTerrainEnv,MODES
from training_public.rough_reference_v04 import ReferenceTerrain,evaluate_one,fetch_reference,verify_graph

C=json.loads((ROOT/"configs/rough_reference_guided_v04.json").read_text())
class CommonGuidance:
    def set_gains(self,gains):
        self.gains=gains;self.cross_integral=0.;self.last_guidance_step=-1
    def reset(self,*,seed=None,options=None):
        self.cross_integral=0.;self.last_guidance_step=-1
        return super().reset(seed=seed,options=options)
    def proprio(self):
        o,R,vel=super().proprio()
        if not hasattr(self,"gains"):return o,R,vel
        d=self.data;g=self.gains;yaw=math.atan2(R[1,0],R[0,0]);y=float(d.qpos[1])
        if self.t!=self.last_guidance_step:
            self.cross_integral=float(np.clip(self.cross_integral+.02*y,-.6,.6));self.last_guidance_step=self.t
        world_y=-np.clip(g["cross_gain"]*y+g["integral_gain"]*self.cross_integral,-g["cross_limit"],g["cross_limit"])
        desired=math.atan2(world_y,self.speed);dyaw=math.atan2(math.sin(desired-yaw),math.cos(desired-yaw))
        c,s=math.cos(yaw),math.sin(yaw)
        cmd=np.array([c*self.speed+s*world_y,-s*self.speed+c*world_y,np.clip(g["yaw_gain"]*dyaw,-.8,.8)])
        cmd=np.clip(cmd,[0.,-.4,-.8],[.95,.4,.8])*min(1.,self.t/25)
        o[6:9]=cmd
        return o,R,vel

class GuidedBaseline(CommonGuidance,MultiTerrainEnv):pass
class GuidedReference(CommonGuidance,ReferenceTerrain):pass

def run(output,cache,reference_dir):
    output.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(reference_dir);graph=verify_graph(path)
    cal=[]
    for idx,g in enumerate(C["calibration_gains"]):
        env=GuidedReference(cache,"fixed",path,C["order"],flat=True);env.set_gains(g)
        rows=[evaluate_one(env,s,f"flat_guidance_{idx}") for s in C["calibration_seeds"]]
        cal.append({"index":idx,"gains":g,"trials":rows})
    def rank(c):
        r=c["trials"];return (sum(x["reached"] for x in r),-sum(x["fallen"] for x in r),-sum(x["status"]=="OUT_OF_CORRIDOR" for x in r),-float(np.mean([x["mean_vx_error_mps"] for x in r])))
    chosen=max(cal,key=rank);qualified=all(r["reached"] and not r["fallen"] for r in chosen["trials"])
    rep={"scope":"new shared world-to-body course follower; distinct from original v03 protocol; same commands across policies","graph":graph,"calibration":cal,"chosen":chosen["index"],"qualified":qualified,"test":{}}
    (output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    if not qualified:return
    for mode in MODES:
        envs={"frozen":GuidedBaseline(cache,mode),"rough_measured":GuidedReference(cache,mode,path,C["order"]),"rough_plane_ablation":GuidedReference(cache,mode,path,C["order"],"plane")}
        rep["test"][mode]={}
        for arm,env in envs.items():
            env.set_gains(chosen["gains"])
            rep["test"][mode][arm]=[evaluate_one(env,s,arm) for s in C["test"][mode]]
            (output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
