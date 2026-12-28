# SPDX-License-Identifier: Apache-2.0
"""Repeat static oracle renders for raw pose/gate diagnostics; no new scenes or physics.
This is an offline conditional analysis, not a recalibration or promotion.
"""
import argparse,gzip,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public import nav_v01 as old,nav_memory_v64 as v64
from training_public.rescue_marker_pan_v169 import make_model,NativeCamera
from training_public.rescue_marker_pan_report_v171 import PanRuntime,read
from training_public.rescue_marker_detector_v164 import accept,RAW_GATE,evaluate_pose
from training_public.rescue_marker_motion_report_v168 import locked_gates,describe
from benchmark.fetch_assets import ensure_assets

class RecordingRuntime(PanRuntime):
    def report(self,rgb,xy,yaw,view):
        result,self.last=super().report(rgb,xy,yaw,view);return result,self.last

def replay(job):
    cache,r=job;cache=Path(cache);ls=r["layout_seed"];rs=r["robot_seed"]
    if not r["candidates"]:return dict(seed=ls,candidates=[])
    boxes,goal=v64.family(ls);m,meta=make_model(cache,ls,rs,"oracle_diag",boxes,goal);cam=NativeCamera(m,meta);cam.runtime=RecordingRuntime()
    data=[];gate=locked_gates()["full_locked"]
    try:
        for i,c in enumerate(r["candidates"]):
            d=mj.MjData(m);x,y=c["body_xy_m"];yaw=c["body_yaw_rad"]
            d.qpos[:3]=[x,y,.34];d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
            ids=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n) for n in old.NAMES];d.qpos[m.jnt_qposadr[ids]]=old.DEFAULT;mj.mj_forward(m,d)
            row,rgb,vis,clear=cam.capture(d,i,np.array([x,y]),yaw,"front");det=cam.runtime.last
            pose=det["pose"];raw=accept(det,RAW_GATE);locked=accept(det,gate)
            checks=dict(rgb=row["rgb_sha"]==c["rgb_sha"],visible=row["visible_mask_sha"]==c["visible_mask_sha"],
                clear=row["clear_mask_sha"]==c["clear_mask_sha"],locked=locked==(c["report"] is not None))
            if not all(checks.values()):raise RuntimeError((ls,i,checks))
            reasons=[]
            if not raw:reasons.append("no_valid_unique_pose")
            elif not locked:
                if pose["min_side_px"]<gate["min_side_px"]:reasons.append("min_side")
                if pose["border_margin_px"]<gate["min_border_px"]:reasons.append("border_margin")
                if pose["reprojection_rms_px"]>gate["max_rms_px"]:reasons.append("reprojection_rms")
            data.append(dict(index=i,actual_qualified=c["visibility"]["actual_qualified"],detected_ids=det["detected_ids"],raw_pose=raw,locked_pose=locked,
                reject_reasons=reasons,pose=pose,error=evaluate_pose(det,row["evaluator_truth_cv_m"]) if raw else None,hash_parity=checks))
    finally:cam.close()
    return dict(seed=ls,candidates=data)

def summarize(rows):
    allq=[c for r in rows for c in r["candidates"] if c["actual_qualified"]];raw=[c for c in allq if c["raw_pose"]];locked=[c for c in allq if c["locked_pose"]]
    return dict(repeated_rgb_renders=sum(len(r["candidates"]) for r in rows),repeated_segmentation_renders=2*sum(len(r["candidates"]) for r in rows),dynamics_steps=0,
        qualified_candidates=len(allq),qualified_raw_pose_candidates=len(raw),qualified_locked_pose_candidates=len(locked),
        qualified_raw_pose_scenes=sum(any(c["actual_qualified"] and c["raw_pose"] for c in r["candidates"]) for r in rows),
        qualified_locked_pose_scenes=sum(any(c["actual_qualified"] and c["locked_pose"] for c in r["candidates"]) for r in rows),
        raw_reject_rms=sum("reprojection_rms" in c["reject_reasons"] for c in raw),raw_reject_border=sum("border_margin" in c["reject_reasons"] for c in raw),
        raw_rms_px=describe([c["pose"]["reprojection_rms_px"] for c in raw]),
        raw_relative_position_error_m=describe([c["error"]["position_error_m"] for c in raw]),
        locked_relative_position_error_m=describe([c["error"]["position_error_m"] for c in locked]))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--path",type=Path,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    cache=ensure_assets(a.cache);original=read(a.path/"oracle_test_rows.json.gz")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(replay,[(str(cache.resolve()),r) for r in original]))
    out=dict(summary=summarize(rows),receipts=rows)
    (a.path/"static_test_pose_diagnostic.json.gz").write_bytes(gzip.compress((json.dumps(out,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    print(json.dumps(out["summary"],indent=2),flush=True)
