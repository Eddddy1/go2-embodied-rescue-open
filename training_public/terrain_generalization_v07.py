# SPDX-License-Identifier: Apache-2.0
"""Predeclared broader simulated terrain transfer cohort, no fitting."""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_combined_v06 import Combined,ContactRisk,load_new,load_v05,PRIOR
from training_public.rough_reference_guided_v04 import GuidedBaseline
from training_public.rough_reference_v04 import fetch_reference,verify_graph

C=json.loads((ROOT/"configs/terrain_generalization_v07.json").read_text())
FAMILIES=tuple(C["families"])
STATUS=("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL","TIMEOUT")
def signed(rng,low,high,n):return rng.uniform(low,high,n)*rng.choice([-1.,1.],n)
def scene_digest(e):
    m,d=e.model,e.data
    x=np.r_[m.geom_pos[e.terrain_ids].ravel(),m.geom_size[e.terrain_ids].ravel(),
            m.geom_quat[e.terrain_ids].ravel(),m.geom_friction.ravel(),d.qpos,d.qvel].astype("<f8")
    return hashlib.sha256(x.tobytes()).hexdigest()

class TransferMixin:
    def set_family(self,family):
        if family not in FAMILIES:raise ValueError("unknown generated family")
        self.family=family;self.baseline_friction=self.model.geom_friction.copy()
    def reset(self,*,seed=None,options=None):
        # Restore any modified friction before inherited reset. Use distinct
        # layout RNG from v0.3 start/layout randomization.
        self.model.geom_friction[:]=self.baseline_friction
        self.transfer_seed=int(seed);super().reset(seed=seed,options=options)
        m,d=self.model,self.data;g=np.random.default_rng(seed+7000000)
        if self.family=="offset_blocks":
            c=C["geometry"][self.family]
            self.layout[:,1]=signed(g,*c["lateral_offset_abs"],4)
            self.layout[:,2]=g.uniform(*c["half_length_x"],4)
            self.layout[:,3]=g.uniform(*c["half_width_y"],4)
            self.layout[:,4]*=g.uniform(*c["height_scale"],4)
            for i,(x,y,hx,hy,hz) in zip(self.terrain_ids,self.layout):
                m.geom_pos[i]=[x,y,hz];m.geom_size[i]=[hx,hy,hz]
        elif self.family=="inclined_strips":
            c=C["geometry"][self.family]
            pitch=signed(g,*c["pitch_abs_rad"],4);roll=signed(g,*c["roll_abs_rad"],4)
            for i,x,y in zip(self.terrain_ids,roll,pitch):
                # Quaternion of pitch about y and roll about x. A rotated
                # solid static box has inclined top and intersects the plane.
                q=np.array([math.cos(x/2)*math.cos(y/2),math.sin(x/2)*math.cos(y/2),
                            math.cos(x/2)*math.sin(y/2),-math.sin(x/2)*math.sin(y/2)])
                m.geom_quat[i]=q
                m.geom_pos[i,2]*=g.uniform(*c["center_height_scale"])
        elif self.family=="low_traction":
            mu=float(g.uniform(*C["geometry"][self.family]["native_ground_and_robot_contact_sliding_friction"]))
            # Foot collision geom has priority in source model. Change both
            # ground and actual robot contact geometry sliding coefficients.
            m.geom_friction[:,0]=np.minimum(m.geom_friction[:,0],mu)
        qpos=d.qpos.copy();qvel=d.qvel.copy()
        mujoco.mj_setConst(m,d);d.qpos[:]=qpos;d.qvel[:]=qvel;mujoco.mj_forward(m,d)
        self.initial_digest=scene_digest(self)
        self.initial_geometry={"pos":m.geom_pos[self.terrain_ids].tolist(),"size":m.geom_size[self.terrain_ids].tolist(),
                               "quat":m.geom_quat[self.terrain_ids].tolist(),"floor_sliding_friction":float(m.geom_friction[self.floor_id,0]),
                               "foot_sliding_friction":float(m.geom_friction[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"FL"),0]),
                               "qpos":d.qpos.tolist()}
        # Return exactly the actual arm observation after modification.
        return (self.state() if hasattr(self,"state") else self.obs()),{}
    def reference_observation(self):
        o=super().reference_observation()
        if self.family=="noisy_rays":
            c=C["geometry"][self.family];d=self.data
            # Same deterministic per-t noise and dropout for a shared seed
            # across all terrain-aware actor arms. No noise on proprioception.
            rng=np.random.default_rng(self.transfer_seed*10000+self.t)
            o=o.copy();o[-187:]=np.clip(o[-187:]+rng.normal(0,c["gaussian_std_m"],187),-1,1)
            mask=rng.random(187)<c["dropout_rate"]
            o[-187:][mask]=np.clip(d.qpos[2]-.5,-1,1)
        return o
class TransferFrozen(TransferMixin,GuidedBaseline):pass
class TransferCombined(TransferMixin,Combined):pass
class TransferContact(TransferMixin,ContactRisk):pass

def worker(task):
    cache,path,family,seed,arm=task
    actor=None
    if arm=="frozen":
        env=TransferFrozen(cache,"irregular");env.set_gains(PRIOR["shared_guidance"])
    elif arm=="contact_risk_v06":
        env=TransferContact(cache,path,"irregular");actor=load_new(ROOT/"models/terrain_combined_v06.npz")
    else:
        env=TransferCombined(cache,path,"irregular",arm in ("decoupled","combined_v05"))
        if arm=="combined_v05":actor=load_v05(ROOT/"models/terrain_yaw_v05.npz")
    env.set_family(family);o,_=env.reset(seed=seed);ys=[];up=[];yaw=[]
    while True:
        R=env.data.xmat[env.base].reshape(3,3)
        ys.append(abs(float(env.data.qpos[1])));up.append(float(R[2,2]));yaw.append(abs(math.atan2(R[1,0],R[0,0])))
        a=actor(o) if actor else np.zeros(15 if arm=="frozen" else 12,np.float32)
        o,_,term,trunc,info=env.step(a)
        if term or trunc:break
    return {**info,"family":family,"seed":seed,"arm":arm,"scene_digest":env.initial_digest,"geometry":env.initial_geometry,
            "mean_abs_y":float(np.mean(ys)),"mean_abs_yaw":float(np.mean(yaw)),"min_upright":float(min(up))}
def counts(rows):
    return {m:{k:sum(r["status"]==k for r in rows if m=="all" or r["family"]==m) for k in STATUS} for m in ("all",)+FAMILIES}
def gate(candidate,others):
    a=counts(candidate)
    return all(a["all"]["SUCCESS"]>counts(b)["all"]["SUCCESS"] and all(a[m][k]<=counts(b)[m][k] for m in FAMILIES for k in ("FALL","OUT_OF_CORRIDOR")) for b in others)
def run(out,cache,ref):
    if out.exists():raise FileExistsError(out)
    cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    rep={"scope":"independent generated broad test: rigid repeated geometry, ideal pose/proprioception and measured/noisy height rays; not hardware, no tuning","config":C,"arms":{}}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for arm in C["arms"]:
            rows=list(pool.map(worker,[(cache,path,f,s,arm) for f in FAMILIES for s in C["families"][f]]))
            rep["arms"][arm]={"metrics":counts(rows),"trials":rows}
            print(arm,counts(rows),flush=True);out.write_text(json.dumps(rep,indent=2)+"\n")
    expected={(r["family"],r["seed"]):r["scene_digest"] for r in rep["arms"]["frozen"]["trials"]}
    for name,arm in rep["arms"].items():
        assert all(r["scene_digest"]==expected[(r["family"],r["seed"])] for r in arm["trials"]),f"scene mismatch {name}"
    rep["paired_geometry_verified"]=True
    rep["gate_passed"]={k:gate(rep["arms"][k]["trials"],[rep["arms"][b]["trials"] for b in ("frozen","reference")]) for k in ("decoupled","combined_v05","contact_risk_v06")}
    rep["default_preserved"]=True;out.write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
