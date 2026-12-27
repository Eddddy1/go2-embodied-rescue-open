# SPDX-License-Identifier: Apache-2.0
"""Whole-leg static clearance over real strip from actual native pre-contact states.
No simulation step in the IK/path scan and no mutation of the live parent.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_common_v118 import plant,packhash,DOMAINS
from training_public.terrain_ssqp_strip_v127 import run_one,STRIP_SCENE,X1,RADIUS,H

RESERVE=.005
LANDINGS=[1.262,1.282,1.302,1.322,1.342,1.362]
PHASES=13
LEGS=("FL","FR","RL","RR")

def limb_ids(m,leg):
    foot=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,leg)
    joints=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,f"{leg}_{part}_joint") for part in ("hip","thigh","calf")]
    qa=m.jnt_qposadr[joints];va=m.jnt_dofadr[joints];lo=m.jnt_range[joints,0];hi=m.jnt_range[joints,1]
    bodies={mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,f"{leg}_{part}") for part in ("hip","thigh","calf")}
    geoms=[i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in bodies and ((m.geom_contype[i]!=0) or (m.geom_conaffinity[i]!=0))]
    assert foot in geoms and len(geoms)>1 and min(joints)>=0
    return foot,qa,va,lo,hi,geoms

def obb_aabb_distance_lower_bound(m,d,a,b):
    ids=np.array([a,b]);R=d.geom_xmat[ids].reshape(-1,3,3);box=m.geom_aabb[ids]
    center=d.geom_xpos[ids]+np.einsum("nij,nj->ni",R,box[:,:3])
    half=np.einsum("nij,nj->ni",abs(R),box[:,3:])
    lo=center-half;hi=center+half
    return float(np.linalg.norm(np.maximum(0.,np.maximum(lo[0]-hi[1],lo[1]-hi[0]))))

def ik(m,d,leg,target,seed_joints=None,native_only=False):
    foot,qa,va,lo,hi,geoms=limb_ids(m,leg)
    if seed_joints is not None:d.qpos[qa]=np.clip(seed_joints,lo,hi)
    jac=np.zeros((3,m.nv));count=0
    for k in range(60):
        mj.mj_forward(m,d);count+=1
        delta=np.asarray(target)-d.geom_xpos[foot];err=float(np.linalg.norm(delta))
        if err<.001:break
        mj.mj_jacGeom(m,d,jac,None,foot);J=jac[:,va]
        dq=J.T@np.linalg.solve(J@J.T+1e-5*np.eye(3),delta)
        d.qpos[qa]=np.clip(d.qpos[qa]+np.clip(dq,-.12,.12),lo,hi)
    mj.mj_forward(m,d);count+=1
    err=float(np.linalg.norm(np.asarray(target)-d.geom_xpos[foot]))
    strip=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"terrain_0");ground=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"floor")
    fromto=np.zeros(6);dist={}
    for i in geoms:
        a=float(mj.mj_geomDistance(m,d,i,strip,10.,fromto))
        b=float(mj.mj_geomDistance(m,d,i,ground,10.,fromto))
        aabb=obb_aabb_distance_lower_bound(m,d,i,strip)
        # AABB separation is a rigorous lower bound. The native cylinder-box
        # query intermittently returns zero for distant thighs; never equate
        # that zero itself with intersection when disjoint AABBs certify clearance.
        effective=a if native_only else (aabb if aabb>0 else a)
        dist[int(i)]=dict(strip=effective,strip_native_raw=a,strip_aabb_lower_bound=aabb,ground=b,name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i),body=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[i])))
    nonfoot=min(v["strip"] for i,v in dist.items() if i!=foot)
    ground_nonfoot=min(v["ground"] for i,v in dist.items() if i!=foot)
    return dict(target=np.asarray(target).tolist(),actual=d.geom_xpos[foot].tolist(),error_m=err,leg_qpos=d.qpos[qa].tolist(),min_strip_clearance_m=min(v["strip"] for v in dist.values()),min_nonfoot_strip_clearance_m=nonfoot,min_nonfoot_ground_clearance_m=ground_nonfoot,geoms=dist,forward_calls=count,distance_queries=2*len(geoms))

def pose_path(start,goal,phase):
    # Two-segment clearance-first path: sweep laterally at the actual
    # pre-descent z (or 8cm above the top + foot radius, whichever lower
    # bound is larger), then vertically lower at the landing x/y.
    high=max(start[2],H+RADIUS+.03)
    if phase<.5:
        u=phase/.5;p=(1-u)*np.asarray(start)+u*np.array([goal[0],goal[1],high])
    else:
        u=(phase-.5)/.5;p=np.array([goal[0],goal[1],(1-u)*high+u*goal[2]])
    return p

def interpolate(snapshots,stage):
    exact=[a for a in snapshots if a["stage"]==stage]
    if exact:return np.asarray(exact[0]["qpos"])
    lo=max((a for a in snapshots if a["stage"]<=stage),key=lambda a:a["stage"])
    hi=min((a for a in snapshots if a["stage"]>=stage),key=lambda a:a["stage"])
    t=(stage-lo["stage"])/(hi["stage"]-lo["stage"])
    a=(1-t)*np.asarray(lo["qpos"])+t*np.asarray(hi["qpos"]);a[3:7]/=np.linalg.norm(a[3:7]);return a

def scan(m,snapshots,leg,landing,native_only=False):
    # Actual pre-descent snapshot stage 166, before nominal lowering begins.
    first=next(a for a in snapshots if a["stage"]==166)
    last=max(a["stage"] for a in snapshots)
    foot,qa,va,lo,hi,geoms=limb_ids(m,leg)
    start=np.asarray(first["feet"][LEGS.index(leg)])
    goal=np.array([landing,start[1],RADIUS])
    rows={}
    for mode in ("fixed_root","observed_root"):
        d=mj.MjData(m);joints=None;items=[]
        for i,phase in enumerate(np.linspace(0.,1.,PHASES)):
            stage=166+phase*(last-166)
            q=np.asarray(first["qpos"]) if mode=="fixed_root" else interpolate(snapshots,stage)
            d.qpos[:]=q;d.qvel[:]=0.
            target=pose_path(start,goal,phase)
            rr=ik(m,d,leg,target,joints,native_only=native_only);joints=np.asarray(rr["leg_qpos"])
            rr["phase"]=float(phase);items.append(rr)
        # Positive whole leg/foot vs strip and nonfoot vs ground, reach tolerance.
        minimum=min(x["min_strip_clearance_m"] for x in items)
        ground=min(x["min_nonfoot_ground_clearance_m"] for x in items)
        maxerr=max(x["error_m"] for x in items)
        dq=np.diff(np.array([x["leg_qpos"] for x in items]),axis=0)
        seconds=(last-166)*.024
        qvel=float(np.max(np.abs(dq))/(seconds/(PHASES-1))) if seconds>0 else 1e6
        rows[mode]=dict(feasible=bool(minimum>=RESERVE and ground>=0. and maxerr<=.003 and qvel<=30.),min_strip_m=minimum,min_nonfoot_ground_m=ground,max_ik_error_m=maxerr,max_segment_joint_rate_rad_s=qvel,items=items)
    return dict(landing_x=landing,goal_center=goal.tolist(),start_center=start.tolist(),scan=rows)

def run_capture(task):
    upstream,cache,domain,seed,pose=task
    r=run_one((upstream,cache,"capture",domain,seed,pose,"oracle_region",{"capture":True}))
    # Rebuild same model outside parent dynamics, check contract exact.
    m,d,*rest=plant(cache,domain,seed,pose,scene_xml=STRIP_SCENE)
    contract=rest[-1]
    assert contract=={k:r["contract"][k] for k in contract}
    snaps=r["snapshots"]
    assert all(packhash(a["integration"])==a["sha"] for a in snaps)
    # restore complete actual integration state into a new MjData.
    if not any(a["stage"]==166 for a in snaps) or max(a["stage"] for a in snaps)<170:
        r["static_scan"]={"available":False};return r
    dclone=mj.MjData(m);start=next(s for s in snaps if s["stage"]==166)
    mj.mj_setState(m,dclone,np.asarray(start["integration"]),mj.mjtState.mjSTATE_INTEGRATION)
    restored=np.zeros_like(start["integration"],dtype=float);mj.mj_getState(m,dclone,restored,mj.mjtState.mjSTATE_INTEGRATION)
    assert packhash(restored)==start["sha"]
    raw=[scan(m,snaps,"FL",x,native_only=True) for x in LANDINGS]
    raw_summary=[{"landing_x":a["landing_x"],"scan":{k:{key:v[key] for key in ("feasible","min_strip_m","min_nonfoot_ground_m","max_ik_error_m","max_segment_joint_rate_rad_s")}|{"forward_calls":sum(i["forward_calls"] for i in v["items"]),"distance_queries":sum(i["distance_queries"] for i in v["items"])} for k,v in a["scan"].items()}} for a in raw]
    r["static_scan"]={"available":True,"restored_sha":packhash(restored),"leg":"FL","source_stages":[166,max(s["stage"] for s in snaps)],"samples":[scan(m,snaps,"FL",x) for x in LANDINGS],"raw_first_scan_summary":raw_summary}
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[(a.upstream.resolve(),a.cache.resolve(),d,13000+i,p) for i,d in enumerate(DOMAINS) for p in ("mpc_nominal","reference_default")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=[]
        for r in pool.map(run_capture,tasks):
            s=r["static_scan"];print(r["domain"],r["pose"],r["status"],r["steps"],s.get("available"),[(x["landing_x"],x["scan"]["fixed_root"]["feasible"],x["scan"]["observed_root"]["feasible"]) for x in s.get("samples",[])],flush=True);rr.append(r)
            if len(rr)%2==0 or len(rr)==len(tasks):
                (a.out/f"capture_{(len(rr)-1)//2:03d}.json.xz").write_bytes(lzma.compress(json.dumps(rr[-(len(rr)%2 or 2):],separators=(",",":"),allow_nan=False).encode(),preset=3))
def vertical_scan(m,live,leg):
    """Hypothetical actual-x vertical lowering with untouched live state.
    Static admission only; no MuJoCo dynamics steps.
    """
    d=mj.MjData(m);d.qpos[:]=live.qpos;d.qvel[:]=0.
    foot,*_=limb_ids(m,leg);start=live.geom_xpos[foot].copy()
    q=None;items=[]
    for z in np.linspace(start[2],RADIUS,7):
        p=np.r_[start[:2],z];r=ik(m,d,leg,p,q);q=np.asarray(r["leg_qpos"]);items.append(r)
    clearance=min(r["min_strip_clearance_m"] for r in items)
    ground=min(r["min_nonfoot_ground_clearance_m"] for r in items)
    error=max(r["error_m"] for r in items)
    return dict(foot_center=start.tolist(),min_clearance_m=clearance,min_nonfoot_ground_m=ground,max_error_m=error,admitted=bool(clearance>=RESERVE and ground>=0. and error<=.003),forward_calls=sum(x["forward_calls"] for x in items),distance_queries=sum(x["distance_queries"] for x in items))

if __name__=="__main__":main()
