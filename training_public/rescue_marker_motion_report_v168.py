# SPDX-License-Identifier: Apache-2.0
"""RGB/odometry-only observer and offline archive summarization.
No simulator, policy or true camera pose accepted by the runtime interface.
"""
import hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.rescue_marker_detector_v164 import Detector,RAW_GATE,wilson
from training_public.rescue_marker_report_v165 import relative_report

PROTOTYPE_MOUNT=np.array([.22,0.,.06])
OPTICAL_MOUNT=np.array([.36,0.,.08])
GATE_SHA="87380590b8d3e5718a8cae87e20ac15108dffb411d5989513d29bf17f09ddd34"
GATE_PATH=Path(__file__).resolve().parents[1]/"evidence/rescue_marker_v165/locked_gate.json"
ARMS=("full_raw","full_locked","contract64_locked")

def locked_gates():
    raw=GATE_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=GATE_SHA:raise ValueError("locked calibration differs")
    q=json.loads(raw)["resolutions"]
    return dict(full_raw=RAW_GATE,full_locked=q["full"]["selected_gate"],contract64_locked=q["contract64"]["selected_gate"])

def estimate_world_xy(camera_cv,odom_xy,odom_yaw,mount=PROTOTYPE_MOUNT):
    """Level body-camera approximation; no physical pose or truth input."""
    x,y,z=np.asarray(camera_cv,float)
    bx,by=z+mount[0],-x+mount[1]
    c,s=math.cos(odom_yaw),math.sin(odom_yaw)
    return np.asarray(odom_xy)+np.array([c*bx-s*by,s*bx+c*by])

class RuntimeObserver:
    """The only runtime observer input is RGB and estimated planar odometry."""
    def __init__(self,mount=PROTOTYPE_MOUNT):
        self.detector=Detector();self.gates=locked_gates();self.mount=np.asarray(mount,float).copy()
    def report(self,rgb,odom_xy,odom_yaw):
        full=self.detector.detect(rgb,"full");low=self.detector.detect(rgb,"contract64")
        arms={}
        for arm,det in (("full_raw",full),("full_locked",full),("contract64_locked",low)):
            r=relative_report(det,self.gates[arm])
            if r is not None:
                r["estimated_world_xy_m"]=estimate_world_xy(r["camera_cv_xyz_m"],odom_xy,odom_yaw,self.mount).tolist()
                r["world_pose_scope"]="estimated planar odometry; level body-camera approximation"
            arms[arm]=r
        return arms,dict(full=full,contract64=low)

def parity(rows):
    groups={}
    for r in rows:groups.setdefault((r["layout_seed"],r["robot_seed"],r["domain"]),[]).append(r)
    receipts=[]
    for k,rr in groups.items():
        original=next(r for r in rr if r["mode"]=="original")
        checks={}
        for arm in ("augmented","observed"):
            c=next(r for r in rr if r["mode"]==arm)
            fields=("status","success","duration_s","goal_error_m","travel_m","odometry_xy_error_m","obstacle_contact","physics","trace")
            checks[arm]={f:original[f]==c[f] for f in fields}
        receipts.append(dict(layout_seed=k[0],robot_seed=k[1],domain=k[2],checks=checks,
            all_equal=all(all(v.values()) for v in checks.values())))
    return receipts

def describe(values):
    return dict(n=len(values),median=float(np.median(values)) if values else None,p95=float(np.quantile(values,.95)) if values else None,max=max(values) if values else None)
def summarize(rows):
    observed=[r for r in rows if r["mode"]=="observed"]
    result=dict(routes=len(rows),native_steps=sum(r["physics"]["native_steps"] for r in rows),
        numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in rows),
        status=dict(Counter(r["status"] for r in observed)),observed_routes=len(observed),
        rgb_renders=sum(r.get("native_rgb_renders",0) for r in observed),segmentation_renders=sum(r.get("native_segmentation_renders",0) for r in observed),arms={})
    def ratio(a,key):
        n=len(a);k=sum(x[key] for x in a);return dict(n=n,k=k,wilson95=wilson(k,n))
    for arm in ARMS:
        scenes=[];frames=[]
        for r in observed:
            present=r["marker"]["target_present"];fs=r["frames"]
            rr=[f for f in fs if f["reports"][arm] is not None]
            first=rr[0] if rr else None
            scene=dict(seed=r["layout_seed"],kind=r["marker"]["marker_kind"],present=present,report=bool(first),
                any_visible=any(f["any_visible"] for f in fs),mostly_visible=any(f["mostly_visible"] for f in fs),
                first_report_tick=None if first is None else first["tick"],first_report_visible=None if first is None else first["any_visible"],
                first_error=None if first is None else first["errors"][arm],nav_status=r["status"])
            scenes.append(scene)
            frames.extend(dict(present=present,report=f["reports"][arm] is not None,mostly_visible=f["mostly_visible"],any_visible=f["any_visible"]) for f in fs)
        pos=[s for s in scenes if s["present"]];neg=[s for s in scenes if not s["present"]]
        err=[s["first_error"] for s in pos if s["first_error"] is not None]
        result["arms"][arm]=dict(scene_present=ratio(pos,"report"),scene_absent_false=ratio(neg,"report"),
            scene_any_visible=ratio([s for s in pos if s["any_visible"]],"report"),scene_mostly_visible=ratio([s for s in pos if s["mostly_visible"]],"report"),
            frame_present=ratio([f for f in frames if f["present"]],"report"),frame_absent_false=ratio([f for f in frames if not f["present"]],"report"),
            frame_mostly_visible=ratio([f for f in frames if f["mostly_visible"]],"report"),
            world_xy_error_m=describe([e["world_xy_error_m"] for e in err]),
            offline_exact_pose_world_xy_error_m=describe([e["offline_exact_pose_world_xy_error_m"] for e in err]),
            relative_position_error_m=describe([e["relative"]["position_error_m"] for e in err]),
            range_error_m=describe([e["relative"]["range_error_m"] for e in err]),
            bearing_error_deg=describe([e["relative"]["bearing_error_deg"] for e in err]),
            scenes=scenes)
    if any(r["mode"]=="original" for r in rows):result["parity"]=parity(rows)
    return result


def projected_visibility(marker,frame):
    """Offline-only full-square projection; catches frame clipping and self-occlusion.
    It does not modify the runtime detector, gate or navigation.
    """
    from training_public.rescue_marker_contract import W,H,SIDE,intrinsics
    if not marker["target_present"]:return dict(front_facing=False,full_in_frame=False,projected_area_px=None,visible_over_projection=None,qualified_visible=False)
    yaw=marker["board_yaw"];normal=-np.array([math.cos(yaw),math.sin(yaw),0.])
    right=np.array([math.sin(yaw),-math.cos(yaw),0.]);up=np.array([0.,0.,1.])
    face=np.asarray(marker["true_face_world"]);p=np.asarray(frame["evaluator_camera_pos_m"])
    R=np.asarray(frame["evaluator_camera_matrix"])
    world=np.array([face+SIDE/2*(a*right+b*up) for a,b in ((-1,1),(1,1),(1,-1),(-1,-1))])
    local=(world-p)@R;cv=local*np.array([1.,-1.,-1.])
    front=bool((p-face)@normal>0)
    if np.any(cv[:,2]<=0):return dict(front_facing=front,full_in_frame=False,projected_area_px=None,visible_over_projection=None,qualified_visible=False)
    K=intrinsics();uv=(cv@K.T)[:,:2]/cv[:,2,None]
    full=bool(np.all(uv[:,0]>=2.) and np.all(uv[:,0]<=W-3) and np.all(uv[:,1]>=2.) and np.all(uv[:,1]<=H-3))
    area=float(abs(uv[:,0]@np.roll(uv[:,1],-1)-uv[:,1]@np.roll(uv[:,0],-1))/2.)
    ratio=min(1.,frame["visible_pixels"]/area) if area>0 else 0.
    return dict(front_facing=front,full_in_frame=full,projected_area_px=area,visible_over_projection=ratio,
        qualified_visible=bool(front and full and frame["visible_pixels"]>=100 and ratio>=.8))

def visibility_audit(rows):
    result={}
    for mode in sorted(set(r["mode"] for r in rows if r.get("frames"))):
        subset=[r for r in rows if r["mode"]==mode and r["marker"]["target_present"]]
        scenes=[]
        for r in subset:
            labels=[projected_visibility(r["marker"],f) for f in r["frames"]]
            qualified=[f for f,l in zip(r["frames"],labels) if l["qualified_visible"]]
            scenes.append(dict(seed=r["layout_seed"],marker_kind=r["marker"]["marker_kind"],
              nav_status=r["status"],any_visible=any(f["any_visible"] for f in r["frames"]),
              mostly_visible=any(f["mostly_visible"] for f in r["frames"]),
              full_in_frame=sum(l["full_in_frame"] and l["front_facing"] for l in labels),
              qualified_frames=len(qualified),qualified=bool(qualified),
              arms={k:dict(any_report=any(f["reports"][k] is not None for f in r["frames"]),
                           qualified_frame_reports=sum(f["reports"][k] is not None for f in qualified)) for k in ARMS}))
        result[mode]=dict(present_scenes=len(scenes),any_visible_scenes=sum(s["any_visible"] for s in scenes),
          mostly_visible_scenes=sum(s["mostly_visible"] for s in scenes),qualified_scenes=sum(s["qualified"] for s in scenes),
          qualified_frames=sum(s["qualified_frames"] for s in scenes),
          arms={k:dict(qualified_scene_reports=sum(s["qualified"] and s["arms"][k]["any_report"] for s in scenes),
                       qualified_frame_reports=sum(s["arms"][k]["qualified_frame_reports"] for s in scenes)) for k in ARMS},scenes=scenes)
    return result

def world_error_audit(rows):
    """Offline decomposition using native camera transform only after reporting."""
    A=np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]]) # body <- MuJoCo camera
    result={}
    for mode in sorted(set(r["mode"] for r in rows if r.get("frames"))):
        rec={}
        for k in ARMS:
            receipts=[]
            for r in rows:
                if r["mode"]!=mode or not r.get("frames") or not r["marker"]["target_present"]:continue
                first=next((f for f in r["frames"] if f["reports"][k] is not None),None)
                if first is None:continue
                mount=np.asarray(r["marker"].get("camera_mount_body_m",PROTOTYPE_MOUNT))
                Rc=np.asarray(first["evaluator_camera_matrix"]);pc=np.asarray(first["evaluator_camera_pos_m"])
                Rb=Rc@A.T;pb=pc-Rb@mount;true_yaw=math.atan2(Rb[1,0],Rb[0,0])
                truth=np.asarray(r["marker"]["true_face_world"]);v=np.asarray(first["reports"][k]["camera_cv_xyz_m"])
                estimate=np.asarray(first["reports"][k]["estimated_world_xy_m"])
                true_planar=estimate_world_xy(v,pb[:2],true_yaw,mount)
                exact=(pc+Rc@np.array([v[0],-v[1],-v[2]]))[:2]
                receipts.append(dict(seed=r["layout_seed"],tick=first["tick"],
                    actual_body_xy_m=pb[:2].tolist(),actual_body_yaw_rad=true_yaw,
                    odom_xy_error_m=float(np.linalg.norm(np.asarray(first["odom_xy_m"])-pb[:2])),
                    odom_yaw_error_deg=math.degrees(abs(math.atan2(math.sin(first["odom_yaw_rad"]-true_yaw),math.cos(first["odom_yaw_rad"]-true_yaw)))),
                    estimate_minus_true_planar_xy_m=(estimate-true_planar).tolist(),
                    true_planar_minus_exact_xy_m=(true_planar-exact).tolist(),
                    exact_minus_marker_xy_m=(exact-truth[:2]).tolist(),
                    estimated_xy_error_m=float(np.linalg.norm(estimate-truth[:2])),
                    true_planar_xy_error_m=float(np.linalg.norm(true_planar-truth[:2])),
                    exact_camera_pose_xy_error_m=float(np.linalg.norm(exact-truth[:2]))))
            rec[k]={key:describe([a[key] for a in receipts]) for key in ("odom_xy_error_m","odom_yaw_error_deg","estimated_xy_error_m","true_planar_xy_error_m","exact_camera_pose_xy_error_m")}
            rec[k]["first_report_receipts"]=receipts
        result[mode]=rec
    return result

def reported_frame_errors(rows):
    result={}
    for k in ARMS:
        frames=[dict(seed=r["layout_seed"],tick=f["tick"],time_s=f["sim_time_s"],
          relative_m=f["errors"][k]["relative"]["position_error_m"],world_xy_m=f["errors"][k]["world_xy_error_m"],
          offline_exact_xy_m=f["errors"][k]["offline_exact_pose_world_xy_error_m"])
          for r in rows if r["marker"]["target_present"] for f in r["frames"] if f["errors"][k] is not None]
        result[k]=dict(n=len(frames),unique_scenes=len(set(x["seed"] for x in frames)),frames=frames)
    return result

def archive_audit(path):
    import gzip
    data={s:json.loads(gzip.open(path/f"{s}_routes.json.gz","rt").read()) for s in ("parity","development","test")}
    result={s:dict(visibility=visibility_audit(rows),world_error=world_error_audit(rows)) for s,rows in data.items()}
    (path/"test_reported_frame_errors.json").write_text(json.dumps(reported_frame_errors(data["test"]),indent=2)+"\n")
    return result

def montage(path,out):
    """Fixed native archive examples, not a continuous video."""
    import gzip
    from PIL import Image,ImageDraw,ImageFont
    dev=json.loads(gzip.open(path/"development_routes.json.gz","rt").read())
    test=json.loads(gzip.open(path/"test_routes.json.gz","rt").read())
    selections=[]
    # Same physical scene 16704 on prototype and optical arm; closest archived image
    # to the optical first report. The exact timestamps are printed for transparency.
    opt=next(r for r in dev if r["layout_seed"]==16704 and r["mode"]=="observed")
    best=next((f["tick"] for f in opt["frames"] if f["reports"]["full_locked"]),0)
    for mode in ("prototype","observed"):
        r=next(r for r in dev if r["layout_seed"]==16704 and r["mode"]==mode)
        selections.append((r,best,"dev paired optical audit"))
    # First fixed seed per marker type, not selected for success.
    for k in ("clear","oblique","occluded","other","lookalike"):
        r=next(r for r in test if r["marker"]["marker_kind"]==k)
        candidates=[f for f in r["frames"] if f["reports"]["full_locked"]]
        tick=candidates[0]["tick"] if candidates else max(r["frames"],key=lambda f:f["visible_pixels"])["tick"]
        selections.append((r,tick,"locked first seed per marker type"))
    # Explicitly label the sole locked test report, not representative success.
    r=next((r for r in test if any(f["reports"]["full_locked"] for f in r["frames"])),None)
    if r is not None:
        tick=next(f["tick"] for f in r["frames"] if f["reports"]["full_locked"])
        selections.append((r,tick,"sole locked report; physical goal timeout"))
    W,H=640,278
    canvas=Image.new("RGB",(2*W,((len(selections)+1)//2)*H+64),"#f2f4f6");d=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",22)
    except OSError:font=ImageFont.load_default();title=font
    d.text((12,10),"Native moving-camera marker benchmark | RGB and evaluator mask",font=title,fill="#142738")
    d.text((12,40),"Simulated instrumented marker only; masks never used by the observer.",font=font,fill="#415366")
    for i,(r,t,label) in enumerate(selections):
        x=i%2*W;y=64+i//2*H
        with np.load(path/r["sample_archive"],allow_pickle=False) as z:
            j=int(np.argmin(np.abs(z["ticks"]-t)));tick=int(z["ticks"][j]);im=Image.fromarray(z["rgb"][j]);mask=Image.fromarray(z["visible_mask"][j].astype(np.uint8)*255).convert("RGB")
            canvas.paste(im,(x,y+22));canvas.paste(mask,(x+320,y+22))
        frame=next(f for f in r["frames"] if f["tick"]==tick)
        d.text((x+4,y+3),f'{r["layout_seed"]} {r["marker"]["marker_kind"]} {r["mode"]} t={tick/10:.1f}s',font=font,fill="#142738")
        d.text((x+4,y+263),f'{label}; full report={bool(frame["reports"]["full_locked"])}; pixels={frame["visible_pixels"]}',font=font,fill="#415366")
    out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--montage",type=Path)
    a=p.parse_args();q=archive_audit(a.path)
    (a.path/"projection_world_audit.json").write_text(json.dumps(q,indent=2)+"\n")
    if a.montage:montage(a.path,a.montage)
