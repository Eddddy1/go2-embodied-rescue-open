# SPDX-License-Identifier: Apache-2.0
"""RGB-only rescue fiducial detector and fixed-camera relative pose estimate.

The known marker side and virtual pinhole calibration are inputs; no scene
pose, visibility label, segmentation or geometry is accepted by the detector.
Instrumented target proxy, not human detection or hardware validation.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from training_public.rescue_marker_contract import W,H,SIDE,TARGET_ID,dictionary,intrinsics,sha

RESOLUTIONS=("full","contract64")
def observation(rgb,res):
    rgb=np.asarray(rgb)
    if rgb.shape!=(H,W,3) or rgb.dtype!=np.uint8:raise ValueError("expected native RGB frame")
    if res=="full":return rgb,intrinsics()
    if res=="contract64":
        return np.asarray(Image.fromarray(rgb).resize((64,64),Image.Resampling.BILINEAR)),intrinsics(64,64)
    raise ValueError(res)

def marker_pose(corners,K):
    h=SIDE/2.
    obj=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],np.float64)
    corners=np.asarray(corners,np.float64).reshape(4,2)
    try:options=cv2.solvePnPGeneric(obj,corners,K,np.zeros(5),flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:return None
    candidates=[]
    if options[0]:
        for rv,tv in zip(options[1],options[2]):
            t=np.asarray(tv).reshape(3)
            if not np.isfinite(t).all() or not np.isfinite(rv).all() or t[2]<=0:continue
            rot=cv2.Rodrigues(rv)[0]
            if np.any((obj@rot.T+t)[:,2]<=0):continue
            pts=cv2.projectPoints(obj,rv,tv,K,np.zeros(5))[0].reshape(4,2)
            err=float(np.sqrt(np.mean(np.sum((pts-corners)**2,axis=1))))
            if np.isfinite(err):candidates.append((err,t,np.asarray(rv).reshape(3)))
    if not candidates:return None
    candidates.sort(key=lambda x:x[0]);err,t,r=candidates[0]
    return dict(tvec_cv_m=t.tolist(),rotation_vector=r.tolist(),reprojection_rms_px=err,positive_pose_solutions=len(candidates),second_rms_px=candidates[1][0] if len(candidates)>1 else None)

class Detector:
    def __init__(self):
        params=cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector=cv2.aruco.ArucoDetector(dictionary(),params)
    def detect(self,rgb,res="full"):
        im,K=observation(rgb,res);height,width=im.shape[:2]
        gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        corners,ids,rejected=self.detector.detectMarkers(gray)
        ids=[] if ids is None else [int(x) for x in ids.ravel()]
        index=[i for i,x in enumerate(ids) if x==TARGET_ID]
        result=dict(resolution=res,detected_ids=ids,target_count=len(index),rejected_quads=len(rejected),pose=None)
        if len(index)!=1:return result
        pts=np.asarray(corners[index[0]]).reshape(4,2)
        pose=marker_pose(pts,K)
        if pose is None:return result
        edge=np.linalg.norm(np.roll(pts,1,axis=0)-pts,axis=1)
        margin=min(float(pts.min()),float(width-1-pts[:,0].max()),float(height-1-pts[:,1].max()))
        pose.update(corners_px=pts.tolist(),min_side_px=float(edge.min()),border_margin_px=margin)
        result["pose"]=pose
        return result

def accept(r,gate):
    p=r["pose"]
    if p is None:return False
    return bool(p["min_side_px"]>=gate["min_side_px"] and p["reprojection_rms_px"]<=gate["max_rms_px"]
        and p["border_margin_px"]>=gate["min_border_px"])

RAW_GATE=dict(min_side_px=0.,max_rms_px=1e6,min_border_px=0.)
def gates(res):
    for side in ((0.,8.,12.,16.,20.) if res=="full" else (0.,4.,6.,8.,10.)):
        for rms in (.25,.5,1.,2.,1e6):
            yield dict(min_side_px=side,max_rms_px=rms,min_border_px=2.)

def evaluate_pose(det,truth):
    if det["pose"] is None or truth is None:return None
    p=np.asarray(det["pose"]["tvec_cv_m"]);t=np.asarray(truth,float)
    err=float(np.linalg.norm(p-t));dist=float(abs(np.linalg.norm(p)-np.linalg.norm(t)))
    cos=float(p@t/(np.linalg.norm(p)*np.linalg.norm(t)))
    return dict(position_error_m=err,range_error_m=dist,bearing_error_deg=float(math.degrees(math.acos(np.clip(cos,-1.,1.)))))

def load_and_detect(path,split):
    rec=json.loads((path/f"{split}_scene_receipts.json").read_text())
    detector=Detector();rows=[];file=None;last=None
    for scene in rec["scenes"]:
        if scene["shard"]!=last:
            if file is not None:file.close()
            last=scene["shard"];file=np.load(path/last,allow_pickle=False)
        i=scene["shard_index"];assert int(file["seeds"][i])==scene["seed"]
        for frame in scene["frames"]:
            k=frame["frame"];im=file["rgb"][i,k];vm=file["visible_mask"][i,k];cm=file["clear_mask"][i,k]
            assert sha(im)==frame["rgb_sha"] and sha(vm)==frame["mask_sha"] and sha(cm)==frame["clear_sha"]
            assert int(vm.sum())==frame["visible_pixels"] and int(cm.sum())==frame["clear_pixels"]
            # Detector API receives only the RGB, never frame labels or masks.
            detections={res:detector.detect(im,res) for res in RESOLUTIONS}
            row=dict(seed=scene["seed"],family=scene["family"],dim=scene["dim"],target_present=scene["target_present"],frame=k,
                visible_pixels=frame["visible_pixels"],clear_pixels=frame["clear_pixels"],visible_fraction=frame["visible_fraction"],
                any_visible=frame["any_visible"],mostly_visible=frame["mostly_visible"],
                truth_cv_m=frame["truth_cv_m"],detections=detections,
                errors={res:evaluate_pose(detections[res],frame["truth_cv_m"]) for res in RESOLUTIONS})
            rows.append(row)
    if file is not None:file.close()
    return rows

def wilson(k,n):
    if n==0:return None
    p=k/n;z=1.95996398454;den=1+z*z/n
    center=(p+z*z/(2*n))/den;radius=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [max(0.,center-radius),min(1.,center+radius)]

def metrics(rows,res,gate,required=1):
    rr=[r|{"accepted":accept(r["detections"][res],gate)} for r in rows]
    scene={}
    for r in rr:scene.setdefault(r["seed"],[]).append(r)
    reports=[]
    for seed,a in scene.items():
        hits=[r for r in a if r["accepted"]]
        report=hits[required-1] if len(hits)>=required else None
        reports.append(dict(seed=seed,family=a[0]["family"],dim=a[0]["dim"],target_present=a[0]["target_present"],
            any_visible=any(r["any_visible"] for r in a),mostly_visible=any(r["mostly_visible"] for r in a),
            report=report is not None,report_frame=report["frame"] if report else None,
            report_visible=report["any_visible"] if report else False,error=report["errors"][res] if report else None))
    def ratio(a,k):
        n=len(a);s=sum(r[k] for r in a)
        return dict(count=n,positive=s,wilson95=wilson(s,n))
    pos=[r for r in reports if r["target_present"]];neg=[r for r in reports if not r["target_present"]]
    mostly=[r for r in pos if r["mostly_visible"]];vis=[r for r in pos if r["any_visible"]]
    # Every target-present scene stays in the denominator. Any/mostly-visible
    # stratification comes solely from independent evaluator segmentation.
    err=[r["error"] for r in pos if r["report"] and r["error"] is not None]
    errs={}
    for k in ("position_error_m","range_error_m","bearing_error_deg"):
        v=[a[k] for a in err];errs[k]=dict(n=len(v),median=float(np.median(v)) if v else None,p95=float(np.quantile(v,.95)) if v else None,max=max(v) if v else None)
    return dict(resolution=res,gate=gate,required_frames=required,scene_present=ratio(pos,"report"),scene_absent_false=ratio(neg,"report"),
        scene_any_visible=ratio(vis,"report"),scene_mostly_visible=ratio(mostly,"report"),
        frame_present=ratio([r for r in rr if r["target_present"]],"accepted"),frame_absent_false=ratio([r for r in rr if not r["target_present"]],"accepted"),
        frame_mostly_visible=ratio([r for r in rr if r["mostly_visible"]],"accepted"),
        per_family={f:ratio([r for r in reports if r["family"]==f],"report") for f in sorted({r["family"] for r in reports})},
        dim_present=ratio([r for r in pos if r["dim"]],"report"),errors=errs,reports=reports)
def calibrate(rows,res):
    evaluated=[metrics(rows,res,g,1) for g in gates(res)]
    eligible=[q for q in evaluated if q["scene_absent_false"]["positive"]==0
        and q["errors"]["position_error_m"]["n"]>=3 and q["errors"]["position_error_m"]["p95"]<=.20
        and q["errors"]["bearing_error_deg"]["p95"]<=5.]
    if not eligible:return dict(eligible=False,selected_gate=RAW_GATE,reason="no_calibration_gate_passed",grid=len(evaluated))
    # Prioritize scene recall, then mostly-visible recall, then smallest
    # localization error; fixed deterministic order handles exact ties.
    eligible.sort(key=lambda q:(-q["scene_present"]["positive"],-q["scene_mostly_visible"]["positive"],q["errors"]["position_error_m"]["p95"],q["gate"]["min_side_px"],q["gate"]["max_rms_px"]))
    q=eligible[0]
    return dict(eligible=True,selected_gate=q["gate"],grid=len(evaluated),eligible_count=len(eligible),selection=q)
def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--split",choices=("development","calibration","test","negative_stress"),required=True)
    a=p.parse_args();rows=load_and_detect(a.path,a.split)
    (a.path/f"{a.split}_detections.json").write_text(json.dumps(rows,indent=2)+"\n")
    lock=None
    if a.split=="calibration":
        lock={res:calibrate(rows,res) for res in RESOLUTIONS}
        (a.path/"locked_gate.json").write_text(json.dumps(dict(calibration_split="calibration",rules=dict(max_scene_absent_reports=0,min_reported_present_scenes=3,max_scene_pos_p95_m=.20,max_scene_bearing_p95_deg=5.),resolutions=lock),indent=2)+"\n")
    if a.split in ("test","negative_stress"):
        lock=json.loads((a.path/"locked_gate.json").read_text())["resolutions"]
    m={}
    for res in RESOLUTIONS:
        q={"raw":metrics(rows,res,RAW_GATE,1)}
        if lock:
            q["selected_single"]=metrics(rows,res,lock[res]["selected_gate"],1)
            q["selected_two"]=metrics(rows,res,lock[res]["selected_gate"],2)
        m[res]=q
    (a.path/f"{a.split}_metrics.json").write_text(json.dumps(m,indent=2)+"\n")
    for res,v in m.items():
        for arm,q in v.items():print(a.split,res,arm,q["scene_present"],q["scene_absent_false"],q["scene_mostly_visible"],q["errors"],flush=True)
if __name__=="__main__":main()
