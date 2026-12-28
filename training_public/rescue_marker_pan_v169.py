# SPDX-License-Identifier: Apache-2.0
"""Native visual-only virtual camera pan and evaluator-only static waypoint oracle.
No target-driven control, hardware, weapon, or person-detection claims.
"""
import argparse,gzip,hashlib,heapq,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco as mj
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64,nav_clearance_v70 as v70
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.rescue_marker_contract import W,H,FOV,SIDE,TARGET_ID,dictionary,sha
from training_public.rescue_marker_v163 import board_geometry
from training_public.rescue_marker_detector_v164 import evaluate_pose
from training_public.rescue_marker_motion_report_v168 import OPTICAL_MOUNT
from training_public.rescue_marker_motion_v166 import Trace
from training_public.rescue_marker_pan_report_v171 import DIRECTIONS,YAW_DEG,PanRuntime,visibility_partition,summarize,static_summary,old_visibility,read
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

DEV=tuple(range(16900,16908));TEST=tuple(range(17100,17120))
DEV_TYPES=("clear","oblique","occluded","other","clear","distant","lookalike","occluded")
TEST_TYPES=("clear","oblique","occluded","other","lookalike")
MOUNT=OPTICAL_MOUNT
# Fixed before observing results.
GRID_RADIUS=.55;STATIC_CANDIDATES=8;DETOUR_LIMIT_M=2.;CAND_SPACING=.30
def kind(seed):
    return TEST_TYPES[(seed-17100)//4] if seed>=17100 else DEV_TYPES[seed-16900]
def world_scene(seed,boxes):
    """Same v168 placement recipe, fresh seeds and predeclared marker type."""
    rng=np.random.default_rng(seed+48091);k=kind(seed);present=k not in ("other","lookalike")
    lo,hi=(2.90,3.65) if k=="distant" else (1.25,2.75)
    cand=np.c_[rng.uniform(lo,hi,64),rng.choice([-1.,1.],64)*rng.uniform(.40,1.05,64),rng.uniform(.35,.51,64)]
    clear=[c for c in cand if all(abs(c[0]-b[0])>b[2]+.24 or abs(c[1]-b[1])>b[3]+.24 for b in boxes)]
    center=(clear[0] if clear else np.array([1.4,1.9,.42])).copy()
    angle=float(rng.uniform(-.23,.23))
    if k=="oblique":angle=float(rng.choice([-1.,1.])*rng.uniform(.68,.96))
    code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID if present or k=="lookalike" else 23,6)
    if k=="lookalike":
        code=code.copy();i=int(rng.integers(16));r,c=1+i//4,1+i%4;code[r,c]=255-code[r,c]
    world=[];face,names=board_geometry(world,"beacon",center,angle,code)
    world=[x.replace("<geom ",'<geom group="4" ',1) for x in world]
    panel=None
    if k=="occluded":
        panel=[float(center[0]-.12),float(center[1]+.05),float(center[2]),.025,.070,.17]
        world.append(f'<geom name="beacon_occluder" group="5" type="box" pos="{panel[0]} {panel[1]} {panel[2]}" size=".025 .070 .17" rgba=".30 .29 .25 1" contype="0" conaffinity="0"/>')
    return world,dict(marker_kind=k,target_present=present,marker_center=center.tolist(),board_yaw=angle,true_face_world=face.tolist() if present else None,
        target_geoms=names if present else [],scene_marker_xml_sha=hashlib.sha256("".join(world).encode()).hexdigest(),used_fallback=not bool(clear),visual_panel=panel,camera_mount_body_m=MOUNT.tolist())

def camera_name(view):return "beacon_camera" if view=="front" else "beacon_camera_"+view
def make_model(cache,ls,rs,mode,boxes,goal):
    name=f"v169_{ls}_{rs}_{mode}"
    # Independent asset copy, original public asset unmodified.
    tree=ET.parse(cache/"go2/go2.xml");base=tree.find(".//body[@name='base']")
    if base is None:raise ValueError("base not found")
    for view in ("front",) if mode=="front" else DIRECTIONS:
        a=math.radians(YAW_DEG[view]);axes=f"{math.sin(a):.16g} {-math.cos(a):.16g} 0 0 0 1"
        ET.SubElement(base,"camera",name=camera_name(view),pos=" ".join(map(str,MOUNT)),xyaxes=axes,fovy=str(FOV))
    copy=f"go2_{name}_camera.xml";tree.write(cache/"go2"/copy,encoding="unicode")
    v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],goal)
    p=cache/"go2"/f"nav_v03_{name}.xml"
    world,meta=world_scene(ls,boxes)
    txt=p.read_text().replace('file="go2.xml"',f'file="{copy}"')
    txt=txt.replace("</asset>",'<material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset>')
    txt=txt.replace("</worldbody>","".join(world)+"</worldbody>");p.write_text(txt)
    m=mj.MjModel.from_xml_path(str(p))
    ids=[i for i in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("beacon_")]
    assert ids and all(m.geom_group[i] in (4,5) and m.geom_contype[i]==m.geom_conaffinity[i]==0 for i in ids)
    return m,meta

class NativeCamera:
    def __init__(self,m,meta):
        self.m=m;self.meta=meta;self.r=mj.Renderer(m,H,W);self.opt=mj.MjvOption();self.clear=mj.MjvOption()
        self.opt.geomgroup[:]=1;self.clear.geomgroup[:]=1
        for o in (self.opt,self.clear):o.geomgroup[3]=0;o.sitegroup[:]=0
        self.clear.geomgroup[0]=0;self.clear.geomgroup[5]=0
        self.ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["target_geoms"]],int)
        self.runtime=PanRuntime()
    def capture(self,d,tick,xy,yaw,view):
        before=sha(np.r_[d.qpos,d.qvel,d.ctrl]);r=self.r;cam=camera_name(view)
        cid=mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_CAMERA,cam);assert cid>=0
        r.disable_segmentation_rendering();r.update_scene(d,camera=cam,scene_option=self.opt);rgb=r.render().copy()
        report,det=self.runtime.report(rgb,xy,yaw,view)
        r.enable_segmentation_rendering();r.update_scene(d,camera=cam,scene_option=self.opt);seg=r.render().copy()
        vis=np.isin(seg[...,0],self.ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
        r.update_scene(d,camera=cam,scene_option=self.clear);seg=r.render().copy()
        clear=np.isin(seg[...,0],self.ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
        R=d.cam_xmat[cid].reshape(3,3).copy();p=d.cam_xpos[cid].copy();truth=None;error=None
        if self.meta["target_present"]:
            target=np.asarray(self.meta["true_face_world"]);local=R.T@(target-p);truth=np.array([local[0],-local[1],-local[2]])
            if report:
                v=np.asarray(report["camera_cv_xyz_m"]);exact=p+R@np.array([v[0],-v[1],-v[2]])
                error=dict(relative=evaluate_pose(det,truth),world_xy_error_m=float(np.linalg.norm(np.asarray(report["estimated_world_xy_m"])-target[:2])),
                    offline_exact_pose_world_xy_error_m=float(np.linalg.norm(exact[:2]-target[:2])))
        row=dict(tick=tick,view=view,sim_time_s=float(d.time),odom_xy_m=np.asarray(xy).tolist(),odom_yaw_rad=yaw,
            evaluator_camera_pos_m=p.tolist(),evaluator_camera_matrix=R.tolist(),evaluator_truth_cv_m=None if truth is None else truth.tolist(),
            rgb_sha=sha(rgb),visible_mask_sha=sha(vis),clear_mask_sha=sha(clear),visible_pixels=int(vis.sum()),clear_pixels=int(clear.sum()),
            report=report,error=error,detected_ids=det["detected_ids"])
        row["visibility"]=visibility_partition(self.meta,row)
        assert sha(np.r_[d.qpos,d.qvel,d.ctrl])==before
        return row,rgb,vis,clear
    def close(self):self.r.close()

def native(job):
    cache,ls,rs,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    boxes,goal=v64.family(ls);m,meta=make_model(cache,ls,rs,mode,boxes,goal)
    policy=policy_session(cache);tracker=CensorTracker("censor");trace=Trace();physical={};cam=NativeCamera(m,meta)
    frames=[];samples=[];first_report=set();first_qualified=set()
    def control(scan,pos,yaw,goal,cmd):
        replacement=tracker(scan,pos,yaw,goal,cmd);trace.put("command",replacement);return replacement
    def observe(tick,d,xy,yaw):
        for view in ("front",) if mode=="front" else DIRECTIONS:
            f,rgb,vis,clear=cam.capture(d,tick,xy,yaw,view);frames.append(f)
            # Preserve first frame, first report/qualified image per direction, periodic front.
            if tick==0 or (tick%100==0 and view=="front") or (f["report"] and view not in first_report) or (f["visibility"]["actual_qualified"] and view not in first_qualified):
                samples.append((tick,view,rgb,vis,clear))
            if f["report"]:first_report.add(view)
            if f["visibility"]["actual_qualified"]:first_qualified.add(view)
    domain="extreme" if ls%4==3 else "nominal";noise,drop=DOMAINS[domain]
    try:
        row=old.rollout(m,policy,None,f"pan_{ls}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
            timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=control,physics_receipt=physical,
            range_observer=trace.ranges,pose_audit_observer=trace.pose,dynamics_audit_observer=trace.dynamics,camera_audit_observer=observe)
    finally:cam.close()
    row.update(layout_seed=ls,robot_seed=rs,mode=mode,domain=domain,obstacles=boxes.tolist(),goal=goal.tolist(),trace=trace.result(),physics=physical,marker=meta,frames=frames,
        native_rgb_renders=len(frames),native_segmentation_renders=2*len(frames))
    if samples:
        ticks,views,rgbs,vis,clear=zip(*samples);path=out/f"frames_{ls}_{mode}.npz"
        np.savez_compressed(path,ticks=ticks,views=views,rgb=rgbs,visible_mask=vis,clear_mask=clear);row["sample_archive"]=path.name
    print(ls,mode,row["status"],physical["native_steps"],len(frames),flush=True);return row

def blocked_grid(boxes):
    b=v70.boundary(GRID_RADIUS)
    for x,y,hx,hy,_ in boxes:
        b |= np.hypot(np.maximum(np.abs(v70.X-x)-hx,0.),np.maximum(np.abs(v70.Y-y)-hy,0.))<=GRID_RADIUS
    return b
def distances(blocked,start):
    n,m=blocked.shape;dist=np.full((n,m),np.inf)
    if not(0<=start[0]<n and 0<=start[1]<m) or blocked[start]:return dist
    dist[start]=0.;q=[(0.,start)]
    while q:
        d,u=heapq.heappop(q)
        if d!=dist[u]:continue
        y,x=u
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            v=(y+dy,x+dx)
            if not(0<=v[0]<n and 0<=v[1]<m) or blocked[v] or (dy and dx and (blocked[y,v[1]] or blocked[v[0],x])):continue
            nd=d+math.hypot(dy,dx)*old.RES
            if nd<dist[v]:dist[v]=nd;heapq.heappush(q,(nd,v))
    return dist
def segment_intersects_box(a,b,center,half):
    """Analytic evaluator-only center sightline against actual axis-aligned boxes."""
    lo=np.asarray(center)-half;hi=np.asarray(center)+half;d=b-a;tmin,tmax=0.,1.
    for j in range(3):
        if abs(d[j])<1e-12:
            if not lo[j]<=a[j]<=hi[j]:return False
        else:
            u,v=sorted(((lo[j]-a[j])/d[j],(hi[j]-a[j])/d[j]));tmin=max(tmin,u);tmax=min(tmax,v)
            if tmin>tmax:return False
    return True
def center_clear(cam,target,boxes,panel):
    for x,y,hx,hy,hz in boxes:
        if segment_intersects_box(cam,target,np.array([x,y,hz]),np.array([hx,hy,hz])):return False
    if panel and segment_intersects_box(cam,target,np.asarray(panel[:3]),np.asarray(panel[3:])):return False
    return True
def static_candidates(boxes,goal,start,meta):
    """Known world + marker oracle, finite sampled connected-clearance grid; NOT a policy."""
    b=blocked_grid(boxes);ds=distances(b,old.cell(start));dg=distances(b,old.cell(goal));base=float(ds[old.cell(goal)])
    direct=base if math.isfinite(base) else None
    if direct is None:return direct,[],0,0,0
    target=np.asarray(meta["true_face_world"]);normal=-np.array([math.cos(meta["board_yaw"]),math.sin(meta["board_yaw"]),0.])
    all_candidates=[]
    for y,x in np.argwhere(np.isfinite(ds)&np.isfinite(dg)&((ds+dg)<=base+DETOUR_LIMIT_M+1e-9)):
        p=np.array([v70.X[y,x],v70.Y[y,x]])
        delta=target[:2]-p;dist=np.linalg.norm(delta)
        if not .80<=dist<=3.35:continue
        yaw=math.atan2(delta[1],delta[0]);c,s=math.cos(yaw),math.sin(yaw)
        camera=np.r_[p+MOUNT[0]*np.array([c,s]),.34+MOUNT[2]]
        if (camera-target)@normal<=0:continue
        # Deterministic ranking by center-ray feasibility and geometric path length.
        clr=center_clear(camera,target,boxes,meta["visual_panel"])
        all_candidates.append(dict(body_xy_m=p.tolist(),body_yaw_rad=yaw,grid_cell=[int(y),int(x)],start_grid_m=float(ds[y,x]),goal_grid_m=float(dg[y,x]),
            total_grid_m=float(ds[y,x]+dg[y,x]),extra_grid_m=float(ds[y,x]+dg[y,x]-base),center_ray_clear=clr))
    all_candidates.sort(key=lambda q:(not q["center_ray_clear"],q["total_grid_m"],q["grid_cell"]))
    samples=[]
    for q in all_candidates:
        if all(np.linalg.norm(np.array(q["body_xy_m"])-np.array(a["body_xy_m"]))>=CAND_SPACING-1e-9 for a in samples):
            samples.append(q)
        if len(samples)>=STATIC_CANDIDATES:break
    return direct,samples,len(all_candidates),sum(q["center_ray_clear"] for q in all_candidates),int(np.sum(np.isfinite(ds)&np.isfinite(dg)))

def oracle(job):
    cache,ls,rs,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    boxes,goal=v64.family(ls);m,meta=make_model(cache,ls,rs,"oracle",boxes,goal)
    row=dict(layout_seed=ls,robot_seed=rs,goal=goal.tolist(),obstacles=boxes.tolist(),marker=meta,candidates=[],direct_grid_path_m=None,analytic_clear_candidates=0)
    if not meta["target_present"]:return row
    start=v64.start_pose(rs);direct,candidates,n,nclear,nconn=static_candidates(boxes,goal,start,meta)
    row.update(start_xy_m=start.tolist(),direct_grid_path_m=direct,grid_candidate_count=n,analytic_clear_candidates=nclear,connected_cells=nconn)
    if not candidates:return row
    cam=NativeCamera(m,meta);samples=[]
    try:
        for i,q in enumerate(candidates):
            d=mj.MjData(m);x,y=q["body_xy_m"];yaw=q["body_yaw_rad"];d.qpos[:3]=[x,y,.34];d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
            ids=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n) for n in old.NAMES];d.qpos[m.jnt_qposadr[ids]]=old.DEFAULT
            mj.mj_forward(m,d)
            f,rgb,vis,clear=cam.capture(d,i,np.array([x,y]),yaw,"front")
            obstacle_ids={g for g in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or "").startswith("obstacle_")}
            q.update(native_obstacle_contact=any(c.geom1 in obstacle_ids or c.geom2 in obstacle_ids for c in d.contact[:d.ncon]),
                     numeric_valid=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()))
            if f["report"]:f["report"]["world_pose_scope"]="offline hypothetical candidate pose; not odometry localization or physically reached"
            q.update(f);row["candidates"].append(q)
            # Actual static candidate images selected without replacing failures.
            if i==0 or (f["visibility"]["actual_qualified"] and not any(v[0]>0 for v in samples)):samples.append((i,rgb,vis,clear))
    finally:cam.close()
    if samples:
        ids,rgbs,vis,clear=zip(*samples);path=out/f"oracle_{ls}.npz";np.savez_compressed(path,indices=ids,rgb=rgbs,visible_mask=vis,clear_mask=clear);row["sample_archive"]=path.name
    print("oracle",ls,direct,n,nclear,len(candidates),sum(c["visibility"]["actual_qualified"] for c in candidates),flush=True)
    return row

def write(path,rows):path.write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("development","test","oracle_development","oracle_test","old_audit"),required=True)
    p.add_argument("--workers",type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="old_audit":
        q=old_visibility(read(old.ROOT/"evidence/rescue_marker_motion_v168/test_routes.json.gz"));(a.out/"v168_visibility_reaudit.json").write_text(json.dumps(q,indent=2)+"\n");print(q);return
    cache=ensure_assets(a.cache);seeds=DEV if a.split.endswith("development") else TEST
    if a.split.startswith("oracle"):
        jobs=[(str(cache.resolve()),ls,ls+1290,str(a.out.resolve())) for ls in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(oracle,jobs))
        q=static_summary(rows)
    else:
        jobs=[(str(cache.resolve()),ls,ls+1290,mode,str(a.out.resolve())) for ls in seeds for mode in (("front","pan") if a.split=="development" else ("pan",))]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
        multi=[r for r in rows if r["mode"]=="pan"]
        q=dict(arms=summarize(multi),native_attempts=len(rows),native_steps=sum(r["physics"]["native_steps"] for r in rows),
          numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in rows),
          rgb_renders=sum(r["native_rgb_renders"] for r in rows),segmentation_renders=sum(r["native_segmentation_renders"] for r in rows),
          physical_status={k:sum(r["status"]==k for r in multi) for k in sorted(set(r["status"] for r in multi))})
        if a.split=="development":
            pairs=[]
            for ls in seeds:
                x=next(r for r in rows if r["layout_seed"]==ls and r["mode"]=="front");y=next(r for r in rows if r["layout_seed"]==ls and r["mode"]=="pan")
                one=x["frames"];two=[f for f in y["frames"] if f["view"]=="front"]
                pairs.append(dict(seed=ls,trace_equal=x["trace"]==y["trace"],physics_equal=x["physics"]==y["physics"],status_equal=x["status"]==y["status"],
                    front_frames_equal=len(one)==len(two) and all(i["rgb_sha"]==j["rgb_sha"] and i["visible_mask_sha"]==j["visible_mask_sha"] and i["clear_mask_sha"]==j["clear_mask_sha"] for i,j in zip(one,two)),front_frames=len(one)))
            q["paired_parity"]=pairs
    write(a.out/f"{a.split}_rows.json.gz",rows);(a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n");print(json.dumps(q,indent=2),flush=True)
if __name__=="__main__":main()
