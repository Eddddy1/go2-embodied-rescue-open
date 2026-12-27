# SPDX-License-Identifier: Apache-2.0
"""Read-only body-camera observer over the unchanged native flat navigation policy.
A synthetic, instrumented marker is not a victim or person detector.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter
import cv2
import mujoco as mj
import numpy as np
import torch
from training_public import nav_v01 as old, nav_v03 as v3, nav_memory_v64 as v64
from training_public.nav_censor_v82 import CensorTracker, DOMAINS
from training_public.rescue_marker_contract import W,H,FOV,SIDE,TARGET_ID,dictionary,sha
from training_public.rescue_marker_v163 import board_geometry
from training_public.rescue_marker_detector_v164 import Detector, RAW_GATE, evaluate_pose, wilson
from training_public.rescue_marker_motion_report_v168 import (PROTOTYPE_MOUNT,OPTICAL_MOUNT,RuntimeObserver,summarize,ARMS)
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

CAM="beacon_camera"
MODES=("original","augmented","observed")
FAMILIES=("clear","oblique","occluded","other","clear","distant","lookalike","occluded")
SPLITS={"parity":tuple(range(16600,16604)),"development":tuple(range(16700,16708)),"test":tuple(range(16800,16820))}
# Fresh scenes: stable family assignment cycles independently of obstacle family.
def marker_kind(seed):
    if seed>=16800:
        # Locked test: each of five marker types spans all four map families.
        return ("clear","oblique","occluded","other","lookalike")[(seed-16800)//4]
    return FAMILIES[(seed - (16600 if seed<16700 else 16700))%8]

def seed_scene(seed,boxes):
    """Marker placement predetermined by scene seed and obstacle geometry only."""
    rng=np.random.default_rng(seed+48091);kind=marker_kind(seed)
    present=kind not in ("other","lookalike")
    # The marker is a virtual mounted beacon at camera height, not a person.
    # Candidate site selection does not inspect any trajectory, image or result.
    xlo,xhi=(2.90,3.65) if kind=="distant" else (1.25,2.75)
    cand=np.c_[rng.uniform(xlo,xhi,64),rng.choice([-1.,1.],64)*rng.uniform(.40,1.05,64),rng.uniform(.35,.51,64)]
    clear=[]
    for c in cand:
        if all(abs(c[0]-b[0])>b[2]+.24 or abs(c[1]-b[1])>b[3]+.24 for b in boxes):
            clear.append(c)
    # A fallback is fixed even if it is outside the nominal route view.
    center=(clear[0] if clear else np.array([1.4,1.9,.42])).copy()
    angle=float(rng.uniform(-.23,.23))
    if kind=="oblique":angle=float(rng.choice([-1.,1.])*rng.uniform(.68,.96))
    code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID if present or kind=="lookalike" else 23,6)
    if kind=="lookalike":
        code=code.copy();k=int(rng.integers(16));i,j=1+k//4,1+k%4;code[i,j]=255-code[i,j]
    world=[];face,names=board_geometry(world,"beacon",center,angle,code)
    world=[x.replace('<geom ', '<geom group="4" ',1) for x in world]
    if kind=="occluded":
        # Visual-only partial occluder; no new physical obstacle or LiDAR ray.
        # Position is predetermined in front of the board, not camera-dependent.
        world.append(f'<geom name="beacon_occluder" group="5" type="box" pos="{center[0]-.12} {center[1]+.05} {center[2]}" size=".025 .070 .17" rgba=".30 .29 .25 1" contype="0" conaffinity="0"/>')
    return world,dict(marker_kind=kind,target_present=present,marker_center=center.tolist(),board_yaw=angle,
        true_face_world=face.tolist() if present else None,target_geoms=names if present else [],
        scene_marker_xml_sha=hashlib.sha256("".join(world).encode()).hexdigest(),used_fallback=not bool(clear))

def make_model(cache,ls,rs,mode,boxes,goal,optical=False):
    name=f"v166_{ls}_{rs}_{mode}"
    if mode=="original":return v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],goal),None
    # Original public go2.xml is unchanged. Only a fixed visual camera is
    # inserted into a separately generated copy of the licensed asset.
    source=cache/"go2/go2.xml";tree=ET.parse(source);base=tree.find(".//body[@name='base']")
    if base is None:raise ValueError("base not found")
    mount=OPTICAL_MOUNT if optical else PROTOTYPE_MOUNT
    ET.SubElement(base,"camera",name=CAM,pos=" ".join(map(str,mount)),xyaxes="0 -1 0 0 0 1",fovy=str(FOV))
    copy_name=f"go2_{name}_camera.xml";tree.write(cache/"go2"/copy_name,encoding="unicode")
    p=cache/"go2"/f"nav_v03_{name}.xml"
    # Reuse identical original scene generation; only inject noncolliding visuals.
    v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],goal)
    world,meta=seed_scene(ls,boxes)
    text=p.read_text().replace('file="go2.xml"',f'file="{copy_name}"')
    text=text.replace("</asset>",'<material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset>')
    text=text.replace("</worldbody>","".join(world)+"</worldbody>")
    p.write_text(text);m=mj.MjModel.from_xml_path(str(p))
    visual_ids=[i for i in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("beacon_")]
    assert visual_ids and all(m.geom_group[i] in (4,5) and m.geom_contype[i]==m.geom_conaffinity[i]==0 for i in visual_ids)
    meta.update(camera_mount_body_m=mount.tolist(),camera_contract="optical_mesh_only" if optical else "prototype_debug_visuals")
    return m,meta

class CameraAudit:
    """Evaluator runs native renderer. True transforms and masks never enter detector."""
    def __init__(self,m,meta):
        self.r=mj.Renderer(m,H,W);self.opt=mj.MjvOption();self.clear=mj.MjvOption()
        self.opt.geomgroup[:]=1;self.clear.geomgroup[:]=1;self.clear.geomgroup[0]=0;self.clear.geomgroup[5]=0
        optical=meta["camera_contract"]=="optical_mesh_only"
        if optical:
            # Collision proxies and visualization-only sites are not optical surfaces.
            # Visible robot meshes (group 2) and actual environment remain enabled.
            self.opt.geomgroup[3]=0;self.clear.geomgroup[3]=0
            self.opt.sitegroup[:]=0;self.clear.sitegroup[:]=0
        self.runtime=RuntimeObserver(meta["camera_mount_body_m"]);self.meta=meta;self.frames=[];self.samples=[]
        self.cid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,CAM)
        self.ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["target_geoms"]],int)
        assert (self.ids>=0).all() and self.cid>=0
    def __call__(self,tick,d,xy,yaw):
        # Rendering has no authority to alter physics. Compare live state around it.
        before=sha(np.r_[d.qpos,d.qvel,d.ctrl])
        r=self.r
        r.disable_segmentation_rendering();r.update_scene(d,camera=CAM,scene_option=self.opt);rgb=r.render().copy()
        arms,detections=self.runtime.report(rgb,xy,yaw)
        r.enable_segmentation_rendering();r.update_scene(d,camera=CAM,scene_option=self.opt);seg=r.render().copy()
        visible=np.isin(seg[...,0],self.ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
        r.update_scene(d,camera=CAM,scene_option=self.clear);seg=r.render().copy()
        clear=np.isin(seg[...,0],self.ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
        n=int(visible.sum());den=int(clear.sum());fraction=min(1.,n/den) if den else 0.
        R=d.cam_xmat[self.cid].reshape(3,3).copy();p=d.cam_xpos[self.cid].copy()
        truth=None;truth_cv=None
        if self.meta["target_present"]:
            truth=np.asarray(self.meta["true_face_world"]);local=R.T@(truth-p)
            truth_cv=np.array([local[0],-local[1],-local[2]])
        errors={}
        for key,report in arms.items():
            if report is None or truth is None:errors[key]=None;continue
            vec=np.asarray(report["camera_cv_xyz_m"]);exact=p+R@np.array([vec[0],-vec[1],-vec[2]])
            errors[key]=dict(relative=evaluate_pose(detections["contract64" if key.startswith("contract64") else "full"],truth_cv),
                world_xy_error_m=float(np.linalg.norm(np.asarray(report["estimated_world_xy_m"])-truth[:2])),
                offline_exact_pose_world_xy_error_m=float(np.linalg.norm(exact[:2]-truth[:2])))
        assert sha(np.r_[d.qpos,d.qvel,d.ctrl])==before
        row=dict(tick=tick,sim_time_s=float(d.time),odom_xy_m=xy.tolist(),odom_yaw_rad=yaw,
            evaluator_camera_pos_m=p.tolist(),evaluator_camera_matrix=R.tolist(),evaluator_truth_cv_m=None if truth_cv is None else truth_cv.tolist(),
            visible_pixels=n,clear_pixels=den,visible_fraction=fraction,any_visible=n>0,mostly_visible=n>=100 and fraction>=.8,
            rgb_sha=sha(rgb),visible_mask_sha=sha(visible),clear_mask_sha=sha(clear),reports=arms,errors=errors,
            detected_ids={k:v["detected_ids"] for k,v in detections.items()})
        # Retain first, periodic, first report and first mostly-visible RGB+mask.
        # Every frame has hashes, pose and visibility; full scene replay is deterministic.
        sample=(not self.frames or tick%50==0 or (any(arms.values()) and not any(any(f["reports"].values()) for f in self.frames))
                or (row["mostly_visible"] and not any(f["mostly_visible"] for f in self.frames)))
        if sample:self.samples.append((tick,rgb,visible,clear))
        self.frames.append(row)
    def close(self):self.r.close()

class Trace:
    def __init__(self):
        self.hashes={k:hashlib.sha256() for k in ("range","pose","command","dynamics")};self.counts=Counter()
    def put(self,key,*values):
        for v in values:self.hashes[key].update(np.ascontiguousarray(v).tobytes())
        self.counts[key]+=1
    def ranges(self,clean,noisy,drop,pos,yaw):self.put("range",clean,noisy,drop,pos,yaw)
    def pose(self,tick,p,yaw):self.put("pose",tick,p,yaw)
    def dynamics(self,tick,qpos,qvel,ctrl):self.put("dynamics",tick,qpos,qvel,ctrl)
    def result(self):return dict(hashes={k:v.hexdigest() for k,v in self.hashes.items()},counts=dict(self.counts))

def native(job):
    cache,ls,rs,mode,out,domain,optical=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    boxes,goal=v64.family(ls);m,meta=make_model(cache,ls,rs,mode,boxes,goal,optical)
    policy=policy_session(cache);tracker=CensorTracker("censor");trace=Trace();physical={}
    def control(scan,pos,yaw,goal,cmd):
        replacement=tracker(scan,pos,yaw,goal,cmd);trace.put("command",replacement);return replacement
    cam=CameraAudit(m,meta) if mode in ("observed","prototype") else None
    noise,drop=DOMAINS[domain]
    try:
        row=old.rollout(m,policy,None,f"marker_{ls}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
            timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=control,physics_receipt=physical,
            range_observer=trace.ranges,pose_audit_observer=trace.pose,dynamics_audit_observer=trace.dynamics,camera_audit_observer=cam)
    finally:
        if cam:cam.close()
    row.update(layout_seed=ls,robot_seed=rs,mode=mode,domain=domain,obstacles=boxes.tolist(),goal=goal.tolist(),trace=trace.result(),physics=physical,marker=meta)
    if cam:
        row["frames"]=cam.frames
        if cam.samples:
            ticks,rgbs,vis,clear=zip(*cam.samples)
            path=out/(f"frames_{ls}_{rs}_{domain}.npz" if ls<16700 else f"frames_{ls}_{rs}_{domain}_{mode}.npz");np.savez_compressed(path,ticks=ticks,rgb=rgbs,visible_mask=vis,clear_mask=clear)
            row["sample_archive"]=path.name
        row["native_rgb_renders"]=len(cam.frames);row["native_segmentation_renders"]=2*len(cam.frames)
    print(ls,mode,domain,row["status"],physical["native_steps"],len(row.get("frames",[])),flush=True)
    return row

def audit_mount(cache):
    """Reproduce measured native base mesh bounds in the body frame."""
    b,g=v64.family(16600);m=v3.model_scene(cache,"mount_audit",np.c_[b,np.zeros(len(b))],g)
    d=mj.MjData(m);mj.mj_forward(m,d)
    body=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"base");rows=[]
    for i in range(m.ngeom):
        if m.geom_bodyid[i]!=body or m.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:continue
        ix=m.geom_dataid[i];verts=m.mesh_vert[m.mesh_vertadr[ix]:m.mesh_vertadr[ix]+m.mesh_vertnum[ix]]
        v=(verts@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]-d.xpos[body])@d.xmat[body].reshape(3,3)
        rows.append(dict(geom_id=i,group=int(m.geom_group[i]),mesh=mj.mj_id2name(m,mj.mjtObj.mjOBJ_MESH,ix),min_body_xyz_m=v.min(0).tolist(),max_body_xyz_m=v.max(0).tolist()))
    front=max(r["max_body_xyz_m"][0] for r in rows)
    return dict(source_go2_xml_sha256=hashlib.sha256((cache/"go2/go2.xml").read_bytes()).hexdigest(),body_mesh_receipts=rows,
        max_visual_mesh_front_body_x_m=front,prototype_mount_body_m=PROTOTYPE_MOUNT.tolist(),optical_mount_body_m=OPTICAL_MOUNT.tolist(),
        optical_forward_clearance_to_base_mesh_extent_m=float(OPTICAL_MOUNT[0]-front),
        scope="static native mesh vertex transform audit, no dynamics; camera mounting bracket not modeled")
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=(*SPLITS,"mount_audit"),required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    if a.split=="mount_audit":
        (a.out/"mount_audit.json").write_text(json.dumps(audit_mount(cache),indent=2)+"\n");return
    seeds=SPLITS[a.split];jobs=[]
    for i,ls in enumerate(seeds):
        domain="extreme" if i%4==3 else "nominal"
        modes=MODES if a.split=="parity" else ("prototype","observed") if a.split=="development" else ("observed",)
        for mode in modes:
            optical=a.split!="parity" and mode=="observed"
            jobs.append((str(cache.resolve()),ls,ls+1290,mode,str(a.out.resolve()),domain,optical))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    (a.out/f"{a.split}_routes.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    summary=summarize(rows)
    if a.split=="development":
        prior=summarize([r|{"mode":"observed"} for r in rows if r["mode"]=="prototype"])
        paired=[]
        for ls in seeds:
            a0=next(r for r in rows if r["layout_seed"]==ls and r["mode"]=="prototype")
            a1=next(r for r in rows if r["layout_seed"]==ls and r["mode"]=="observed")
            paired.append(dict(layout_seed=ls,trace_equal=a0["trace"]==a1["trace"],physics_equal=a0["physics"]==a1["physics"],status_equal=a0["status"]==a1["status"]))
        summary["prototype"]=prior;summary["optical_pairs"]=paired
    (a.out/f"{a.split}_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
