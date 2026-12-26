# SPDX-License-Identifier: Apache-2.0
"""Measured-range swept footprint guard around learned high-level commands."""
import argparse,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,onnxruntime as ort
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public.nav_terrain_bridge_v07 import make_model
from training_public.nav_terrain_train_v08 import launch,metrics,C as TRAIN
from training_public.nav_terrain_adapter_v07 import BodyTracker
from training_public.nav_v01 import CFG,ANG,rollout,ReactiveGuidance,command
from training_public.nav_v02 import load
from training_public.rough_reference_v04 import fetch_reference,verify_graph
C=json.loads((ROOT/"configs/nav_range_guard_v08.json").read_text())

class SweptRangeGuard:
    def __init__(self,c=C):
        self.c=c;self.avoid=ReactiveGuidance()
    def clear(self,points,cmd,vel):
        if len(points)==0:return True
        # Predict a blended measured + proposed body motion. Ellipse samples
        # are local relative coordinates, not a map or global pose.
        body=.35*np.asarray(vel[3:5])+.65*np.asarray(cmd[:2]);w=.35*vel[2]+.65*cmd[2]
        dt=self.c["horizon_s"]/self.c["steps"];pos=np.zeros(2);yaw=0.
        prev=(points[:,0]/self.c["footprint_half_length_m"])**2+(points[:,1]/self.c["footprint_half_width_m"])**2
        min_seen=prev.copy()
        for _ in range(self.c["steps"]):
            co,si=math.cos(yaw),math.sin(yaw);R=np.array([[co,-si],[si,co]])
            pos+=dt*(R@body);yaw+=dt*w
            co,si=math.cos(yaw),math.sin(yaw);R=np.array([[co,-si],[si,co]])
            q=(points-pos)@R
            dist=(q[:,0]/self.c["footprint_half_length_m"])**2+(q[:,1]/self.c["footprint_half_width_m"])**2
            # If initially close but moving clear, don't impose permanent
            # lockout. Require a new intrusion or additional approach.
            if np.any((dist<1.)&((prev>=1.)|(dist<prev-.035))):return False
            min_seen=np.minimum(min_seen,dist)
        return True
    def __call__(self,scan,cmd,goal_angle,distance,vel):
        if not np.isfinite(scan).all() or not np.isfinite(cmd).all():return np.zeros(3),True
        if distance<.24:return np.zeros(3),False
        points=np.c_[CFG["sensor_origin_forward_m"]+scan*np.cos(ANG),scan*np.sin(ANG)][scan<3.99]
        if self.clear(points,cmd,vel):return cmd,False
        angle,allowed=self.avoid.step(goal_angle,distance,scan);alt=command(angle,distance)
        if not allowed:alt[:2]=0
        if self.clear(points,alt,vel):return alt,True
        pause=np.array([0.,0.,np.clip(alt[2],-.35,.35)])
        return (pause if self.clear(points,pause,vel) else np.zeros(3)),True
def worker(task):
    cache,path,l,rs,mode,arm=task
    torch.set_num_threads(1);m,goal,digest,_,_=make_model(cache,l)
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    terrain=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    net=load(ROOT/"models/nav_v03_dagger.npz");p,yaw=launch(l,mode)
    r=rollout(m,policy_session(cache),None,f"nav_guard_v08_{l}",rs,"continuous_raw",continuous_model=net,
             range_noise_m=TRAIN["range_noise_m"],range_dropout=TRAIN["range_dropout"],goal_override=goal,start_offset_m=.06,initial_yaw_range=.12,
             timeout_s=TRAIN["timeout_s"],terrain_policy=terrain,terrain_command_adapter=BodyTracker(TRAIN["adaptation_params"]),
             start_xy=p,start_yaw=yaw,range_command_guard=SweptRangeGuard() if arm.endswith("guard") else None)
    return {**r,"arm":arm,"layout_seed":l,"family":l%4,"launch":mode,"scene_sha256":digest}
def run(out,cache,ref):
    if out.exists():raise FileExistsError(out)
    cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    rep={"scope":"fresh matched simulation, learned high-level with optional deterministic range fallback; approximate sampled footprint guard, not certified collision avoidance or pure learned arm","config":C,"arms":{}}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for arm in C["arms"]:
            rows=list(pool.map(worker,[(cache,path,l,C["robot_seeds"][i],mode,arm) for l in C["layout_seeds"] for i,mode in enumerate(C["launches"])]))
            rep["arms"][arm]={"metrics":metrics(rows),"trials":rows};print(arm,metrics(rows)["all"],flush=True);out.write_text(json.dumps(rep,indent=2)+"\n")
    a,b=rep["arms"].values()
    assert all((r["layout_seed"],r["seed"],r["scene_sha256"])==(s["layout_seed"],s["seed"],s["scene_sha256"]) for r,s in zip(a["trials"],b["trials"]))
    rep["paired_geometry_verified"]=True;rep["default_preserved"]=True;out.write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
