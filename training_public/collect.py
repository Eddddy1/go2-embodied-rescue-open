# SPDX-License-Identifier: Apache-2.0
"""Collect public MuJoCo teacher episodes + geometry labels for original trainers.

Public-scene data only. The oracle map and pose are used by the teacher and
label generator, not exposed as student features. RGB is first-person from a
camera attached to the body. Rays are reduced horizontal ranges at 10 Hz;
this is a new public sensor contract, not the historical contest renderer.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import mujoco

from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import (
    SPEC,scene_xml,policy_session,rollout,
)

def make_ego_model(scene,cache):
    # Keep pinned model assets unchanged; derived scene XML only adds camera.
    xml=(cache/"go2/go2.xml").read_text()
    marker='<site name="imu" pos="-0.02557 0 0.04232"/>'
    assert marker in xml
    camera='<camera name="ego" pos="0.25 0 0.055" xyaxes="0 -1 0 0 0 1" fovy="75"/>'
    derived=cache/"go2/go2_ego.xml"
    derived.write_text(xml.replace(marker,marker+camera))
    p=cache/"go2"/f"public_training_{scene}.xml"
    p.write_text(scene_xml(scene).replace('file="go2.xml"','file="go2_ego.xml"'))
    return mujoco.MjModel.from_xml_path(str(p))

def corridor_labels(scene,pos,yaw):
    """Short 0.2–0.9 m swept corridor oracle labels: 0 unsafe, 1 supported, 2 unknown."""
    bounds=SPEC["bounds"];spec=SPEC["scenes"][scene]
    labels=[]
    for offset in (-.48,0.,.48):
        theta=yaw+offset;status=1
        for t in np.linspace(.25,.9,5):
            for side in (-.16,0.,.16):
                x=pos[0]+t*math.cos(theta)-side*math.sin(theta)
                y=pos[1]+t*math.sin(theta)+side*math.cos(theta)
                if not(bounds[0]<x<bounds[1] and bounds[2]<y<bounds[3]):
                    if status!=0:status=2
                for cx,cy,hx,hy,hz in spec["obstacles"]+spec["terrain"]:
                    if abs(x-cx)<=hx and abs(y-cy)<=hy and 2*hz>.05:
                        status=0
        labels.append(status)
    return labels

class Observer:
    def __init__(self,m,scene):
        self.m=m;self.scene=scene
        self.base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
        self.renderer=mujoco.Renderer(m,height=64,width=64)
        self.observations=[];self.commands=[];self.trace=[];self.terminal=[]
        self.ticks=[];self.frames=[];self.labels=[]
        self.scan=np.zeros(72,np.float32);self.valid=np.zeros(72,np.float32)
    def __call__(self,t,d,base_obs,cmd,idx,npath,terminal):
        R=d.xmat[self.base].reshape(3,3)
        yaw=math.atan2(R[1,0],R[0,0])
        p=d.qpos[:3].copy()
        gravity=R.T@np.array([0.,0.,-1.])
        if t%5==0:
            # Ray group 0 is static scene geometry. Robot visuals/collision are groups 2/3.
            origin=p+R@np.array([.24,0.,.02]);gid=np.array([-1],np.int32)
            groups=np.array([1,0,0,0,0,0],np.uint8)
            for j in range(72):
                a=yaw+2*math.pi*j/72
                v=np.array([math.cos(a),math.sin(a),0.])
                dist=mujoco.mj_ray(self.m,d,origin,v,groups,True,self.base,gid)
                self.valid[j]=float(0<=dist<=4.)
                self.scan[j]=float(min(max(dist,0),4.)) if self.valid[j] else 4.
            self.renderer.update_scene(d,camera="ego")
            self.frames.append(self.renderer.render().transpose(2,0,1).copy())
            self.ticks.append(t);self.labels.append(corridor_labels(self.scene,p,yaw))
        obs=np.zeros(189,np.float32)
        obs[:45]=base_obs
        # FrozenNavFeatures uses measured gyro and gravity, restore the unscaled gyro.
        obs[:3]=base_obs[:3]/.2;obs[3:6]=gravity
        obs[45:117]=self.scan;obs[117:189]=self.valid
        self.observations.append(obs);self.commands.append(cmd);self.terminal.append(float(terminal))
        self.trace.append({"truth_xyz":p.tolist(),"truth_yaw":yaw,"teacher_waypoint":min(11,int(12*idx/max(npath-1,1)))})
    def close(self):self.renderer.close()
    def save(self,out,scene,seed,result):
        name=f"{scene}_s{seed}";p=out/name
        obs=np.stack(self.observations);ticks=np.array(self.ticks,int)
        rgb=np.stack(self.frames);commands=np.stack(self.commands);terminal=np.array(self.terminal,np.float32)
        np.savez_compressed(str(p)+".inputs.npz",rgb_ticks=ticks,observations=obs,rgb_frames=rgb,command=commands,terminal=terminal)
        p.with_suffix(".jsonl").write_text("\n".join(json.dumps(row) for row in self.trace)+"\n")
        accepted=bool(result["success"] and terminal[ticks].sum()>=3)
        p.with_suffix(".json").write_text(json.dumps({"scope":"new public-scene teacher rollout, not historical competition data","motion_feasible":accepted,"checkpoints":int(accepted),"route_length":1,**result},indent=2)+"\n")
        return accepted,dict(rgb=rgb,lidar=obs[ticks,45:117],valid=obs[ticks,117:189],gravity=obs[ticks,3:6],label=np.array(self.labels,np.int64))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--train-scenes",nargs="+",default=["open","detour"])
    p.add_argument("--validation-scenes",nargs="+",default=["slalom"])
    p.add_argument("--train-seeds",nargs="+",type=int,default=[11,22])
    p.add_argument("--validation-seeds",nargs="+",type=int,default=[33])
    a=p.parse_args()
    if set(a.train_seeds)&set(a.validation_seeds):p.error("train and validation seeds must be disjoint")
    a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache);session=policy_session(cache);rows={};receipts=[]
    for split,scenes,seeds in [("train",a.train_scenes,a.train_seeds),("validation",a.validation_scenes,a.validation_seeds)]:
        directory=a.output/split;directory.mkdir();rows[split]=[]
        for scene in scenes:
            m=make_ego_model(scene,cache)
            for seed in seeds:
                o=Observer(m,scene)
                try:result=rollout(m,session,scene,"astar",seed,cache,observer=o,terminal_hold_steps=25)
                finally:o.close()
                if not o.frames:continue
                accepted,data=o.save(directory,scene,seed,result);rows[split].append(data)
                receipts.append(dict(split=split,scene=scene,seed=seed,accepted_for_navigation=accepted,frames=len(data["label"]),status=result["status"]))
                print(json.dumps(receipts[-1]),flush=True)
        if not rows[split]:raise RuntimeError(f"{split} contains no frames")
        np.savez_compressed(a.output/f"{split}.npz",**{k:np.concatenate([v[k] for v in rows[split]]) for k in rows[split][0]})
    (a.output/"dataset_manifest.json").write_text(json.dumps({"scope":"new public MuJoCo demonstration data; geometry labels; no contest replay","episodes":receipts},indent=2)+"\n")
if __name__=="__main__":main()
