# SPDX-License-Identifier: Apache-2.0
"""Read-only pre/post-state contact receipts for the RL trailing-edge lift."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_strip_v127 import run_one,DOMAINS
from training_public.terrain_ssqp_common_v118 import packhash
from training_public.terrain_event_transfer_v140 import sphere_box_signed

FIRST=2820;LAST=2856

class ContactSync:
    def __init__(self,m,strip,feet):
        self.m=m;self.strip=strip;self.foot=feet[2]
        self.floor=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"floor")
        self.clone=mj.MjData(m);self.rows=[]
        self.state_size=mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION)
        assert self.m.geom_type[self.foot]==mj.mjtGeom.mjGEOM_SPHERE
    def get(self,d):
        z=np.zeros(self.state_size);mj.mj_getState(self.m,d,z,mj.mjtState.mjSTATE_INTEGRATION)
        return z
    def contacts(self,d):
        a=[];f=np.zeros(6)
        for i in range(d.ncon):
            c=d.contact[i]
            if self.foot not in (c.geom1,c.geom2):continue
            j=int(c.geom2 if c.geom1==self.foot else c.geom1)
            if j not in (self.strip,self.floor):continue
            mj.mj_contactForce(self.m,d,i,f)
            a.append(dict(geom1=int(c.geom1),geom2=int(c.geom2),other=int(j),surface="strip" if j==self.strip else "floor",
                dist=float(c.dist),pos=c.pos.tolist(),normal=c.frame[:3].tolist(),force=f.tolist(),efc_address=int(c.efc_address),includemargin=float(c.includemargin)))
        return a
    def same_state(self,state):
        mj.mj_setState(self.m,self.clone,state,mj.mjtState.mjSTATE_INTEGRATION)
        restored=self.get(self.clone);assert packhash(restored)==packhash(state)
        mj.mj_forward(self.m,self.clone)
        d=self.clone;center=d.geom_xpos[self.foot].copy()
        exact=float(sphere_box_signed(center,d.geom_xpos[self.strip],self.m.geom_size[self.strip],self.m.geom_size[self.foot,0],d.geom_xmat[self.strip].reshape(3,3)))
        native=float(mj.mj_geomDistance(self.m,d,self.foot,self.strip,10.,np.zeros(6)))
        assert abs(exact-native)<1e-10
        jac=np.zeros((3,self.m.nv));mj.mj_jacGeom(self.m,d,jac,None,self.foot)
        return dict(state_sha=packhash(state),time=float(d.time),center=center.tolist(),velocity=(jac@d.qvel).tolist(),
            exact=exact,native=native,contacts=self.contacts(d),all_contact_count=int(d.ncon))
    def before(self,d,step,plan):
        # step is one-based forthcoming native integration index.
        if not FIRST<=step<=LAST:return
        state=self.get(d);r=self.same_state(state)
        self.pending=dict(step=step,pre_integration=state.tolist(),pre=r,plan=plan.latest.copy())
    def after(self,d,step):
        if not FIRST<=step<=LAST:return
        real=self.contacts(d);ncon=int(d.ncon);post=self.get(d)
        r=self.pending;r.update(post_integration=post.tolist(),actual_evaluation_contacts=real,actual_ncon=ncon,
                                  post=self.same_state(post))
        self.rows.append(r)

def worker(t):
    up,cache,split,d,s,p,variant=t
    opt=dict(exit_x=1.342,record_all_geometry=True,record_support=True,record_geom=True,geometry_end=179,
             event_transfer=variant,contact_sync=True)
    r=run_one((up,cache,split,d,s,p,"oracle_region",opt));r["variant"]=variant
    capture=r.pop("all_leg_trace")
    # For the sync cohort all native geometry minima summarized (full
    # arrays available in preceding v141). Actual paired state+contact
    # snapshots are kept in full, not simulated or interpolated.
    z=capture["raw_aabb"];raw=z[...,0];bound=z[...,1];dist=np.where(bound>0,bound,raw)
    idx=capture["foot_idx"]
    r["all_geometry_receipt"]=dict(queries=int(dist.size),positions=len(dist),
       per_leg_nonfoot_min=[float(np.min(np.delete(dist[:,j],idx[j],axis=1))) for j in range(4)],
       side_loaded=int(np.sum(capture["loads"][...,2]>1.)),
       raw_sha=packhash(z))
    r.pop("geometry_trace",None)
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--workers",type=int,default=6);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[(a.upstream.resolve(),a.cache.resolve(),"sync",d,14200+i*10,p,"event_edge") for i,d in enumerate(DOMAINS) for p in ("mpc_nominal","reference_default")]
    tasks += [(a.upstream.resolve(),a.cache.resolve(),"reference","low_friction",14110,"mpc_nominal",v) for v in ("event_edge","event_fixed")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["split"],r["domain"],r["seed"],r["pose"],r["variant"],r["qualified"],r["status"],r["steps"],len(r["contact_sync"]),flush=True)
            p=a.out/f'{r["split"]}_{r["seed"]}_{r["pose"]}_{r["variant"]}.json.xz'
            p.write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
