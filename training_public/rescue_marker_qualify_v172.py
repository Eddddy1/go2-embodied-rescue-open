# SPDX-License-Identifier: Apache-2.0
"""Actual native virtual-camera qualification data. No marker-aware navigation.
Scene/true marker/camera truth is used only to label RGB after detection.
"""
import argparse,gzip,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco as mj
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.rescue_marker_contract import W,H,FOV,SIDE,TARGET_ID,dictionary,sha
from training_public.rescue_marker_v163 import board_geometry
from training_public.rescue_marker_detector_v164 import evaluate_pose
from training_public.rescue_marker_motion_report_v168 import OPTICAL_MOUNT
from training_public.rescue_marker_motion_v166 import Trace
from training_public.rescue_marker_pan_report_v171 import DIRECTIONS,YAW_DEG,PanRuntime,estimate_pan_xy,visibility_partition
from training_public.rescue_marker_pan_v169 import NativeCamera,camera_name
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

DYN_SEEDS={"cal":tuple(range(17200,17220)),"test":tuple(range(17400,17420))}
STATIC_SEEDS={"cal":tuple(range(17280,17316)),"test":tuple(range(17480,17516))}
DYN_TYPES=("clear","oblique","occluded","other","lookalike")
STATIC_TYPES=("positive_near","positive_far","positive_oblique","other","one_bit","two_bit","random","other","one_bit")
MOUNT=OPTICAL_MOUNT

def marker_code(rng,kind):
    if kind in ("other",):return cv2.aruco.generateImageMarker(dictionary(),23,6)
    if kind=="random":
        code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6).copy()
        code[1:5,1:5]=rng.integers(0,2,(4,4))*255
        # Avoid accidentally drawing the exact target code in the negative contract.
        original=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6)
        if any(np.array_equal(code,np.rot90(original,k)) for k in range(4)):code[1,1]=255-code[1,1]
        return code
    code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6).copy()
    if kind in ("lookalike","one_bit","two_bit"):
        for j in rng.choice(16,size=2 if kind=="two_bit" else 1,replace=False):
            r,c=1+int(j)//4,1+int(j)%4;code[r,c]=255-code[r,c]
    return code

def board_world(center,angle,code,kind,present):
    world=[];face,names=board_geometry(world,"beacon",np.asarray(center),angle,code)
    world=[x.replace("<geom ",'<geom group="4" ',1) for x in world]
    if kind=="occluded":
        world.append(f'<geom name="beacon_occluder" group="5" type="box" pos="{center[0]-.12} {center[1]+.05} {center[2]}" size=".025 .070 .17" rgba=".30 .29 .25 1" contype="0" conaffinity="0"/>')
    return world,dict(marker_kind=kind,target_present=present,marker_center=np.asarray(center).tolist(),board_yaw=angle,
        true_face_world=face.tolist() if present else None,target_geoms=names if present else [],
        board_face_world=face.tolist(),board_geoms=names,scene_marker_xml_sha=hashlib.sha256("".join(world).encode()).hexdigest(),
        camera_mount_body_m=MOUNT.tolist(),code_bits=code.tolist())

def dynamic_scene(seed,boxes,split):
    k=DYN_TYPES[(seed-DYN_SEEDS[split][0])//4];rng=np.random.default_rng(seed+48091);present=k not in ("other","lookalike")
    cand=np.c_[rng.uniform(1.25,2.75,64),rng.choice([-1.,1.],64)*rng.uniform(.40,1.05,64),rng.uniform(.35,.51,64)]
    clear=[c for c in cand if all(abs(c[0]-b[0])>b[2]+.24 or abs(c[1]-b[1])>b[3]+.24 for b in boxes)]
    center=(clear[0] if clear else np.array([1.4,1.9,.42])).copy()
    angle=float(rng.uniform(-.23,.23))
    if k=="oblique":angle=float(rng.choice([-1.,1.])*rng.uniform(.68,.96))
    world,meta=board_world(center,angle,marker_code(rng,k),k,present);meta["used_fallback"]=not bool(clear)
    return world,meta

def static_scene(seed,split):
    # Independent scene groups: 12 positive and 24 negatives per split,
    # four seeds per type; choose ranges and yaw before looking at RGB.
    k=STATIC_TYPES[(seed-STATIC_SEEDS[split][0])//4];rng=np.random.default_rng(seed+83001)
    present=k.startswith("positive")
    # Dynamic camera optical center at [.36,0,.42] for the nominal pose.
    distance=float(rng.uniform(.85,1.40)) if k=="positive_near" else float(rng.uniform(2.05,3.0)) if k=="positive_far" else float(rng.uniform(1.05,1.95))
    if not present:distance=float(rng.uniform(.75,2.65))
    center=np.array([.36+distance,rng.uniform(-.14,.14),rng.uniform(.37,.48)])
    angle=float(rng.uniform(-.24,.24))
    if k=="positive_oblique" or (not present and seed%3==0):angle=float(rng.choice([-1.,1.])*rng.uniform(.70,1.02))
    world,meta=board_world(center,angle,marker_code(rng,k),k,present)
    # Three predetermined slight viewpoints around the body start, static only.
    poses=[(np.array([-.035,-.04]),-.025),(np.array([0.,0.]),0.),(np.array([.035,.04]),.025)]
    return world,meta,poses

def make_model(cache,seed,mode,boxes,goal,world):
    name=f"v172_{seed}_{mode}";tree=ET.parse(cache/"go2/go2.xml");base=tree.find(".//body[@name='base']")
    if base is None:raise ValueError("base not found")
    views=("front",) if mode.startswith("static") else DIRECTIONS
    for view in views:
        a=math.radians(YAW_DEG[view]);axes=f"{math.sin(a):.16g} {-math.cos(a):.16g} 0 0 0 1"
        ET.SubElement(base,"camera",name=camera_name(view),pos=" ".join(map(str,MOUNT)),xyaxes=axes,fovy=str(FOV))
    copy=f"go2_{name}_camera.xml";tree.write(cache/"go2"/copy,encoding="unicode")
    v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],goal)
    p=cache/"go2"/f"nav_v03_{name}.xml";txt=p.read_text().replace('file="go2.xml"',f'file="{copy}"')
    txt=txt.replace("</asset>",'<material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset>')
    txt=txt.replace("</worldbody>","".join(world)+"</worldbody>");p.write_text(txt)
    m=mj.MjModel.from_xml_path(str(p))
    ids=[i for i in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("beacon_")]
    assert ids and all(m.geom_group[i] in (4,5) and m.geom_contype[i]==m.geom_conaffinity[i]==0 for i in ids)
    return m

class RecordingRuntime(PanRuntime):
    def report(self,rgb,xy,yaw,view):
        result,self.last=super().report(rgb,xy,yaw,view);return result,self.last

class RecordedCamera(NativeCamera):
    def __init__(self,m,meta,static=False):
        super().__init__(m,meta);self.runtime=RecordingRuntime();self.static=static
        if static:
            # For negatives only, mask the physical non-target board so we can
            # verify stimulus exposure. No mask or board identity enters RGB detector.
            self.ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["board_geoms"]],int)
    def capture(self,d,tick,xy,yaw,view):
        f,rgb,vis,clear=super().capture(d,tick,xy,yaw,view);det=self.runtime.last
        f["raw_detection"]=det;pose=det.get("pose");f["raw_error"]=None
        if pose is not None:
            v=np.asarray(pose["tvec_cv_m"]);world=estimate_pan_xy(v,xy,yaw,math.radians(YAW_DEG[view]))
            f["raw_estimated_world_xy_m"]=world.tolist()
            if self.meta["target_present"]:
                R=np.asarray(f["evaluator_camera_matrix"]);p=np.asarray(f["evaluator_camera_pos_m"])
                target=np.asarray(self.meta["true_face_world"]);exact=p+R@np.array([v[0],-v[1],-v[2]])
                f["raw_error"]=dict(relative=evaluate_pose(det,f["evaluator_truth_cv_m"]),world_xy_error_m=float(np.linalg.norm(world-target[:2])),
                  offline_exact_pose_world_xy_error_m=float(np.linalg.norm(exact[:2]-target[:2])))
        if self.static:
            board_meta=self.meta|{"target_present":True,"true_face_world":self.meta["board_face_world"]}
            f["board_visibility"]=visibility_partition(board_meta,f)
            if f["report"]:f["report"]["world_pose_scope"]="known static evaluator candidate pose, not dynamic estimated odometry"
        # Original locked report retained solely for exact baseline cross-check.
        return f,rgb,vis,clear

def dynamic(job):
    cache,seed,split,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    rs=seed+1290;boxes,goal=v64.family(seed);world,meta=dynamic_scene(seed,boxes,split);m=make_model(cache,seed,split,boxes,goal,world)
    policy=policy_session(cache);tracker=CensorTracker("censor");trace=Trace();physical={};cam=RecordedCamera(m,meta)
    frames=[];samples=[];first_raw=set();first_qualified=set()
    def control(scan,pos,yaw,goal,cmd):
        replacement=tracker(scan,pos,yaw,goal,cmd);trace.put("command",replacement);return replacement
    def observe(tick,d,xy,yaw):
        for view in DIRECTIONS:
            f,rgb,vis,clear=cam.capture(d,tick,xy,yaw,view);frames.append(f);raw=f["raw_detection"]["pose"] is not None
            if tick==0 or (tick%100==0 and view=="front") or (raw and view not in first_raw) or (f["visibility"]["actual_qualified"] and view not in first_qualified):
                samples.append((tick,view,rgb,vis,clear))
            if raw:first_raw.add(view)
            if f["visibility"]["actual_qualified"]:first_qualified.add(view)
    domain="extreme" if seed%4==3 else "nominal";noise,drop=DOMAINS[domain]
    try:
        row=old.rollout(m,policy,None,f"qualification_{seed}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
            timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=control,physics_receipt=physical,
            range_observer=trace.ranges,pose_audit_observer=trace.pose,dynamics_audit_observer=trace.dynamics,camera_audit_observer=observe)
    finally:cam.close()
    row.update(layout_seed=seed,robot_seed=rs,domain=domain,marker=meta,frames=frames,obstacles=boxes.tolist(),goal=goal.tolist(),trace=trace.result(),physics=physical)
    if samples:
        ticks,views,rgbs,vis,clear=zip(*samples);path=out/f"dyn_{seed}.npz";np.savez_compressed(path,ticks=ticks,views=views,rgb=rgbs,visible_mask=vis,clear_mask=clear);row["sample_archive"]=path.name
    print(split,"dynamic",seed,row["status"],physical["native_steps"],len(frames),sum(f["raw_detection"]["pose"] is not None for f in frames),flush=True)
    return row

def static(job):
    cache,seed,split,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    world,meta,poses=static_scene(seed,split);m=make_model(cache,seed,"static_"+split,np.empty((0,5)),np.array([3.8,0.]),world)
    cam=RecordedCamera(m,meta,static=True);frames=[];samples=[]
    try:
        for i,(p,yaw) in enumerate(poses):
            d=mj.MjData(m);d.qpos[:3]=[*p,.34];d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
            ids=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n) for n in old.NAMES];d.qpos[m.jnt_qposadr[ids]]=old.DEFAULT;mj.mj_forward(m,d)
            f,rgb,vis,clear=cam.capture(d,i,p,yaw,"front");frames.append(f);samples.append((i,rgb,vis,clear))
    finally:cam.close()
    ticks,rgbs,vis,clear=zip(*samples);path=out/f"static_part_{seed}.npz"
    np.savez_compressed(path,ticks=ticks,rgb=rgbs,visible_mask=vis,clear_mask=clear)
    row=dict(layout_seed=seed,marker=meta,frames=frames,frames_npz=path.name,dynamics_steps=0)
    print(split,"static",seed,meta["marker_kind"],sum(f["raw_detection"]["pose"] is not None for f in frames),flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("cal","test"),required=True);p.add_argument("--mode",choices=("dynamic","static"),required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    if a.split=="test":
        # Immutable calibration must exist before any independent test render/physics.
        lock=a.out/"locked_candidate.json"
        if not lock.is_file():raise RuntimeError("calibration lock required before test")
    ids=DYN_SEEDS[a.split] if a.mode=="dynamic" else STATIC_SEEDS[a.split]
    jobs=[(str(cache.resolve()),seed,a.split,str(a.out.resolve())) for seed in ids]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(dynamic if a.mode=="dynamic" else static,jobs))
    if a.mode=="static":
        all_rgb=[];all_vis=[];all_clear=[]
        for i,r in enumerate(rows):
            part=a.out/r.pop("frames_npz")
            with np.load(part,allow_pickle=False) as z:
                all_rgb.append(z["rgb"]);all_vis.append(z["visible_mask"]);all_clear.append(z["clear_mask"])
            part.unlink();r.update(sample_archive=f"{a.split}_static_images.npz",archive_index=i)
        np.savez_compressed(a.out/f"{a.split}_static_images.npz",seeds=ids,rgb=np.asarray(all_rgb),visible_mask=np.asarray(all_vis),clear_mask=np.asarray(all_clear))
    (a.out/f"{a.split}_{a.mode}.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    print("finished",a.split,a.mode,len(rows),sum(len(r["frames"]) for r in rows),flush=True)
if __name__=="__main__":main()
