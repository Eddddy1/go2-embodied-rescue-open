# SPDX-License-Identifier: Apache-2.0
"""Cross-backend research-only diagnostic: 235D Isaac Lab terrain-scan policy.

The external weights are pinned and fetched separately. No real robot interface,
and no assertion of exact PhysX parity. The export does not carry joint names;
candidate permutations are screened on separate flat development seeds only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request
import urllib.error
import os
import subprocess
import tempfile
import time
import numpy as np
import mujoco
import onnx
import onnxruntime as ort
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,NAMES,DECIMATION,STEP
from training_public.terrain_v03 import MultiTerrainEnv,MODES
from training_public.terrain_v02 import RAY_DOWN,RAY_GROUP
C=json.loads((ROOT/"configs/rough_reference_v04.json").read_text())
LOCK=json.loads((ROOT/"assets/rough_reference_v04_lock.json").read_text())
REFERENCE_SUBPATH=Path("unitree_go2_rough/exported/policy.onnx")

def _matches_reference(b,entry):
    return len(b)==entry["bytes"] and hashlib.sha256(b).hexdigest()==entry["sha256"]

def _publish_reference(p,b,entry):
    if not _matches_reference(b,entry):
        raise ValueError("asset digest mismatch: "+entry["path"])
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(f"{p.name}.{os.getpid()}.partial")
    tmp.write_bytes(b)
    os.replace(tmp,p)

def _fetch_reference_git(dest,missing):
    # Fallback retrieves only raw git objects from the exact pinned public
    # revision. No checkout, install, hook or execution of repository code.
    with tempfile.TemporaryDirectory(prefix="rough-reference-") as tmp:
        def git(*args):
            return subprocess.check_output(["git","-C",tmp,*args],stderr=None)
        git("init","-q")
        git("remote","add","origin",LOCK["source"]+".git")
        git("config","remote.origin.promisor","true")
        git("config","remote.origin.partialclonefilter","blob:none")
        git("fetch","--depth=1","--filter=blob:none","origin",LOCK["revision"])
        if git("rev-parse","FETCH_HEAD").decode().strip()!=LOCK["revision"]:
            raise ValueError("reference revision mismatch")
        for entry in missing:
            _publish_reference(dest/entry["path"],git("show","FETCH_HEAD:"+entry["path"]),entry)

def fetch_reference(dest):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    missing=[]
    for entry in LOCK["files"]:
        p=dest/entry["path"]
        if p.exists():
            if not _matches_reference(p.read_bytes(),entry):
                raise ValueError("reference digest mismatch: "+entry["path"])
        else:
            missing.append(entry)
    # A transient raw CDN error should not stop a reproducible run.
    # Integrity failures are never retried or replaced by an alternate source.
    for i,entry in enumerate(missing):
        try:
            for attempt in range(2):
                try:
                    with urllib.request.urlopen(entry["url"],timeout=60) as r:
                        b=r.read(entry["bytes"]+1)
                    break
                except (urllib.error.URLError,TimeoutError):
                    if attempt==1:raise
                    time.sleep(1)
            _publish_reference(dest/entry["path"],b,entry)
        except (urllib.error.URLError,TimeoutError):
            _fetch_reference_git(dest,missing[i:])
            break
    for entry in LOCK["files"]:
        p=dest/entry["path"]
        if not p.exists() or not _matches_reference(p.read_bytes(),entry):
            raise ValueError("reference digest mismatch: "+entry["path"])
    return dest/REFERENCE_SUBPATH

def verify_graph(path):
    model=onnx.load(str(path),load_external_data=False)
    names=[n.op_type for n in model.graph.node]
    if any(n not in ("Gemm","Elu") for n in names) or len(model.graph.input)!=1 or len(model.graph.output)!=1:
        raise ValueError("unexpected ONNX operator/shape contract")
    def dims(value):return [d.dim_value for d in value.type.tensor_type.shape.dim]
    if dims(model.graph.input[0])!=[1,235] or dims(model.graph.output[0])!=[1,12]:
        raise ValueError("unexpected ONNX dimensions")
    for t in model.graph.initializer:
        for e in t.external_data:
            if e.key=="location" and e.value!="policy.onnx.data":raise ValueError("unexpected external tensor path")
    return {"input":dims(model.graph.input[0]),"output":dims(model.graph.output[0]),"nodes":names,"metadata_count":len(model.metadata_props)}

def permutation(order):
    if order not in C["calibration_orders"]:raise ValueError("unknown order")
    legs=("FL","FR","RL","RR") if order.endswith("FLFRRLRR") else ("FR","FL","RR","RL")
    parts=("hip","thigh","calf")
    names=[f"{leg}_{part}_joint" for part in parts for leg in legs] if order.startswith("type_") else [f"{leg}_{part}_joint" for leg in legs for part in parts]
    return np.array([NAMES.index(n) for n in names],dtype=int)

def scan_offsets():
    # torch.meshgrid(...,indexing='xy'), flatten row-major, x varies fastest.
    x,y=np.meshgrid(np.arange(-8,9)*.1,np.arange(-5,6)*.1,indexing="xy")
    return np.c_[x.ravel(),y.ravel()]

def height_scan(env):
    d,m=env.data,env.model;R=d.xmat[env.base].reshape(3,3)
    yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
    offsets=scan_offsets()@np.array([[c,s],[-s,c]])+d.qpos[:2]
    h=np.empty(len(offsets),np.float32);hit=np.array([-1],np.int32)
    # Original Isaac scan ray origins are base +20m; data.pos_w remains base position.
    for i,xy in enumerate(offsets):
        origin=np.r_[xy,d.qpos[2]+20.]
        distance=mujoco.mj_ray(m,d,origin,RAY_DOWN,RAY_GROUP,True,-1,hit)
        if distance<0:raise RuntimeError("missing ground in reference scan")
        h[i]=np.clip(d.qpos[2]-(origin[2]-distance)-C["scan_height_offset_m"],-1,1)
    return h

class ReferenceTerrain(MultiTerrainEnv):
    def __init__(self,cache,mode,model_path,order,scan_mode="measured",flat=False):
        super().__init__(cache,mode)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.reference=ort.InferenceSession(str(model_path),sess_options=opts,providers=["CPUExecutionProvider"])
        self.perm=permutation(order);self.order=order;self.scan_mode=scan_mode;self.flat=flat
        self.speed=C["command_speed"]
    def reset(self,*,seed=None,options=None):
        o,i=super().reset(seed=seed,options=options);self.reference_last=np.zeros(12,np.float32)
        if self.flat:
            m,d=self.model,self.data;qp=d.qpos.copy();qv=d.qvel.copy()
            m.geom_pos[self.terrain_ids,2]=-1.
            mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
        return self.obs(),i
    def reference_observation(self):
        d=self.data;o,R,vel=self.proprio();cmd=o[6:9]
        scan=height_scan(self)
        # Ablation replaces the measured terrain with an assumed flat plane, keeping base height.
        if self.scan_mode=="plane":scan[:]=np.clip(d.qpos[2]-.5,-1,1)
        x=np.r_[vel[3:6],vel[:3],R.T@np.array([0.,0.,-1.]),cmd,(d.qpos[self.qa]-DEFAULT)[self.perm],
                 d.qvel[self.va][self.perm],self.reference_last,scan].astype(np.float32)
        if x.shape!=(235,) or not np.isfinite(x).all():raise ValueError("bad observation")
        return x
    def reference_action(self,o):
        return self.reference.run(None,{self.reference.get_inputs()[0].name:o[None]})[0].reshape(-1)
    def step(self,action):
        d,m=self.data,self.model;x0=float(d.qpos[0]);o=self.reference_observation()
        raw=self.reference_action(o)
        if raw.shape!=(12,) or not np.isfinite(raw).all():raise ValueError("bad reference action")
        self.reference_last=raw.astype(np.float32).copy()
        mapped=np.zeros(12);mapped[self.perm]=raw
        self.last=mapped.copy()
        target=DEFAULT+C["action_scale_rad"]*mapped
        for _ in range(DECIMATION):
            v=d.qvel[self.va]
            u=25*(target-d.qpos[self.qa])-.5*v
            effort=C["actuator_effort_limit_Nm"];limit=C["actuator_velocity_limit_rad_s"]
            # Isaac Lab DCMotor speed-dependent torque envelope (separate policy contract).
            low=np.clip(-effort*(1+v/limit),-effort,0.)
            high=np.clip(effort*(1-v/limit),0.,effort)
            d.ctrl[self.aids]=np.clip(np.clip(u,low,high),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
        self.t+=1;upright=float(d.xmat[self.base].reshape(3,3)[2,2])
        x,y,z=map(float,d.qpos[:3])
        if x>self.max_x+.015:self.max_x=x;self.stall=0
        else:self.stall+=1
        fallen=self.t>15 and (z<.19 or upright<.55);out=abs(y)>.8 or x<-.5 or x>=5.
        reached=3.25<=x<5. and abs(y)<.35 and not fallen and not out;stuck=self.stall>=200
        status="FALL" if fallen else "OUT_OF_CORRIDOR" if out else "SUCCESS" if reached else "STALL" if stuck else "TIMEOUT" if self.t>=self.horizon else "RUNNING"
        reward=2*(x-x0)/STEP+.06*upright-.08*abs(y)-.05*abs(1-upright)
        reward+=-30 if fallen or out else -12 if stuck else 30 if reached else 0
        return self.obs(),float(reward),bool(fallen or out or reached or stuck),bool(self.t>=self.horizon),{"progress_x_m":x,"max_progress_x_m":max(x,self.max_x),"lateral_m":y,"fallen":bool(fallen),"reached":bool(reached),"steps":self.t,"status":status}
def evaluate_one(env,seed,arm):
    obs,_=env.reset(seed=seed);ret=0.;errors=[];min_upright=1.
    while True:
        d=env.data;R=d.xmat[env.base].reshape(3,3)
        local=R.T@d.qvel[:3]
        errors.append(abs(env.speed*min(1.,env.t/25)-local[0]))
        min_upright=min(min_upright,float(R[2,2]))
        obs,r,term,trunc,info=env.step(np.zeros(15,np.float32));ret+=r
        if term or trunc:break
    row={"seed":seed,"arm":arm,"return":float(ret),"mean_vx_error_mps":float(np.mean(errors)),"min_upright":min_upright,**info}
    print(json.dumps(row),flush=True);return row

def run(out,cache,reference_dir):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(reference_dir);graph=verify_graph(path)
    cal={}
    for order in C["calibration_orders"]:
        env=ReferenceTerrain(cache,"fixed",path,order,flat=True)
        cal[order]=[evaluate_one(env,s,"flat_"+order) for s in C["calibration_seeds"]]
    # Screen the four permutations only on fixed flat development. Tie-break predetermined order.
    def rank(order):
        rows=cal[order];return (sum(r["reached"] for r in rows),-sum(r["fallen"] for r in rows),-sum(r["status"]=="OUT_OF_CORRIDOR" for r in rows),-float(np.mean([r["mean_vx_error_mps"] for r in rows])))
    chosen=max(C["calibration_orders"],key=rank)
    qualified=all(r["reached"] and not r["fallen"] for r in cal[chosen])
    report={"scope":"cross-engine research diagnostic; order chosen on flat development only; not confirmed source joint metadata","graph":graph,"calibration":cal,"chosen":chosen,"qualified":qualified,"test":{}}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    if not qualified:return
    for mode in MODES:
        envs={"frozen":MultiTerrainEnv(cache,mode),"rough_measured":ReferenceTerrain(cache,mode,path,chosen),"rough_plane_ablation":ReferenceTerrain(cache,mode,path,chosen,"plane")}
        report["test"][mode]={}
        for arm,env in envs.items():
            report["test"][mode][arm]=[evaluate_one(env,s,arm) for s in C["test"][mode]]
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
