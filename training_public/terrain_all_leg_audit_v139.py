# SPDX-License-Identifier: Apache-2.0
"""Native four-leg geometry receipts on a known civilian rescue strip."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_strip_v127 import run_one,DOMAINS,X0,X1,H,EROSION,END
from training_public.terrain_leg_clearance_v130 import limb_ids
from training_public.terrain_ssqp_startup_v121 import START_STAGE

LEGS=("FL","FR","RL","RR")

class AllLegCapture:
    def __init__(self,m,d,strip,g):
        self.m=m;self.strip=strip;self.g=g
        self.ids=[];self.foot=[]
        self.labels=[]
        for name in LEGS:
            foot,*_,ids=limb_ids(m,name)
            self.ids.append(ids);self.foot.append(ids.index(foot))
            self.labels.append([mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) for i in ids])
        assert all(len(ids)==5 for ids in self.ids)
        self.flat=np.asarray(self.ids).ravel()
        self.sphere_ids=[self.ids[j][self.foot[j]] for j in range(4)]
        assert all(m.geom_type[i]==mj.mjtGeom.mjGEOM_SPHERE and abs(m.geom_size[i,0]-.022)<1e-12 for i in self.sphere_ids)
        assert m.geom_type[strip]==mj.mjtGeom.mjGEOM_BOX
        self.all_ids=np.r_[self.flat,strip];self.aabb=m.geom_aabb[self.all_ids].copy()
        self.dist=[];self.loads=[];self.feet=[];self.plans=[];self.steps=[]
        self.tmp=np.zeros(6)
        self.proof=[]
    def record(self,d,stage,step,ground,top,side,plan,resolver=None):
        # Read-only post-step kinematics. Native signed geometry query plus
        # independent positive conservative world-AABB separation.
        R=d.geom_xmat[self.all_ids].reshape(-1,3,3)
        center=d.geom_xpos[self.all_ids]+np.einsum("nij,nj->ni",R,self.aabb[:,:3])
        half=np.einsum("nij,nj->ni",abs(R),self.aabb[:,3:])
        lo=center-half;hi=center+half
        sep=np.maximum(0.,np.maximum(lo[:-1]-hi[-1],lo[-1]-hi[:-1]))
        bound=np.linalg.norm(sep,axis=1)
        raw=np.array([mj.mj_geomDistance(self.m,d,int(k),self.strip,10.,self.tmp) for k in self.flat])
        self.dist.append(np.stack((raw,bound),axis=-1).reshape(4,5,2))
        self.loads.append(np.stack((ground,top,side),axis=-1))
        self.feet.append(d.geom_xpos[[self.ids[j][self.foot[j]] for j in range(4)]].copy())
        self.steps.append(step)
        if hasattr(plan,"observe_all"):
            effective=np.where(bound.reshape(4,5)>0,bound.reshape(4,5),raw.reshape(4,5))
            from training_public.terrain_event_transfer_v140 import sphere_box_signed
            exact=sphere_box_signed(self.feet[-1],d.geom_xpos[self.strip],self.m.geom_size[self.strip],.022,d.geom_xmat[self.strip].reshape(3,3))
            assert np.max(abs(exact-raw.reshape(4,5)[np.arange(4),self.foot]))<1e-10
            certificate_values=None
            if self.g.get("record_prospective_certificate"):
                from training_public.terrain_distance_certificate_v153 import checked_certificate
                certificate_values={}
                names={n for boundary,ev in plan.event_map.items() if boundary-4<=stage<=boundary+9 for n in ev["crossing"]}
                for name in sorted(names):
                    j=self.g["foot_names"].index(name)
                    records=[checked_certificate(self.m,d,i,self.strip) for k,i in enumerate(self.ids[j]) if k!=self.foot[j]]
                    value=min(r["lower_m"] for r in records) if all(r is not None for r in records) else None
                    certificate_values[name]=value
                    self.proof.append(dict(step=step,stage=stage,leg=name,nonfoot_lower_m=value,exact_foot_m=float(exact[j]),center=self.feet[-1][j].tolist(),ground_N=float(ground[j]),top_N=float(top[j]),side_N=float(side[j]),geoms=records))
            if resolver is None:plan.observe_all(stage,step,ground,top,side,effective,self.foot,self.feet[-1],exact,certificate_values=certificate_values)
            else:
                decisions=resolver.classify(d,stage,step,plan,exact,top,side,self.feet[-1])
                plan.observe_all(stage,step,ground,top,side,effective,self.foot,self.feet[-1],exact,decisions,certificate_values=certificate_values)
        if step%12==1:
            period=stage//self.g["GAIT_PERIOD"];target={}
            if START_STAGE<=stage<END:
                for n in self.g["SWING_PAIRS"][period%2]:
                    target[n]=[self.g["foothold"](n,period-2).tolist(),self.g["foothold"](n,period).tolist()]
            self.plans.append(dict(stage=stage,period=period,current=plan.latest.copy(),swing_targets=target))
    def finish(self):
        return dict(raw_aabb=np.asarray(self.dist),loads=np.asarray(self.loads),feet=np.asarray(self.feet),
            steps=np.asarray(self.steps,dtype=np.int32),foot_idx=np.asarray(self.foot,dtype=np.int32),
            labels=self.labels,plans=self.plans,prospective_proof=self.proof)

def worker(t):
    upstream,cache,split,d,seed,p,variant,out=t
    opt={"exit_x":1.342,"record_geom":True,"record_support":True,"geometry_end":179,"record_all_geometry":True}
    if variant=="fixed":opt["late_transfer"]="late_confirmed"
    elif variant in ("event","event_fixed","event_edge"):opt["event_transfer"]="event_confirmed" if variant=="event" else variant
    else:raise ValueError(variant)
    r=run_one((upstream,cache,split,d,seed,p,"oracle_region",opt));r["variant"]=variant
    capture=r.pop("all_leg_trace")
    stem=f"{split}_{seed}_{p}_{variant}"
    arrays={k:capture[k] for k in ("raw_aabb","loads","feet","steps","foot_idx")}
    np.savez_compressed(out/(stem+".npz"),**arrays)
    r["all_leg_trace_file"]=stem+".npz"
    r["all_leg_trace_meta"]={k:capture[k] for k in ("labels","plans")}
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=("audit","event","validation"),required=True)
    ap.add_argument("--workers",type=int,default=6);ap.add_argument("--variants",nargs="+",choices=("fixed","event_fixed","event","event_edge"),default=["fixed"])
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    first={"audit":13900,"event":14000,"validation":14100}[a.split]
    groups=[(d,first+i*10+j) for i,d in enumerate(DOMAINS) for j in range(1)]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,v,a.out.resolve()) for d,s in groups for p in ("mpc_nominal","reference_default") for v in a.variants]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["split"],r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],flush=True)
            path=a.out/(r["all_leg_trace_file"].replace(".npz",".json.xz"))
            path.write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
