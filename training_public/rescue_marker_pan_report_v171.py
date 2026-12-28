# SPDX-License-Identifier: Apache-2.0
"""RGB-only virtual pan observer and offline observation-opportunity audits.
The target is a simulated instrumented marker, not a person.
"""
import math,json,gzip
from pathlib import Path
import numpy as np
from training_public.rescue_marker_detector_v164 import Detector,wilson
from training_public.rescue_marker_report_v165 import relative_report
from training_public.rescue_marker_motion_report_v168 import locked_gates,projected_visibility,OPTICAL_MOUNT,describe

DIRECTIONS=("front","left","right")
YAW_DEG={"front":0.,"left":65.,"right":-65.}
ARMS=("front_2hz","cyclic_2hz","all_6hz")

def selected_view(tick):
    # The sequence is fixed before rendering, not chosen by a detector or evaluator.
    return DIRECTIONS[(tick//5)%len(DIRECTIONS)]

def estimate_pan_xy(cv,odom_xy,odom_yaw,relative_yaw,mount=OPTICAL_MOUNT):
    x,y,z=np.asarray(cv,float)
    c,s=math.cos(relative_yaw),math.sin(relative_yaw)
    body=np.asarray(mount[:2])+np.array([c*z+s*x,s*z-c*x])
    c,s=math.cos(odom_yaw),math.sin(odom_yaw)
    return np.asarray(odom_xy)+np.array([c*body[0]-s*body[1],s*body[0]+c*body[1]])

class PanRuntime:
    """Input: actual RGB, estimated XY/yaw and fixed optical orientation only."""
    def __init__(self):
        self.detector=Detector();self.gates=locked_gates()
    def report(self,rgb,xy,yaw,view):
        d=self.detector.detect(rgb,"full")
        report=relative_report(d,self.gates["full_locked"])
        if report:
            report["estimated_world_xy_m"]=estimate_pan_xy(report["camera_cv_xyz_m"],xy,yaw,math.radians(YAW_DEG[view])).tolist()
            report["camera_yaw_mount_deg"]=YAW_DEG[view]
            report["world_pose_scope"]="estimated planar odometry and fixed virtual pan extrinsic; no true pose"
        return report,d

def visibility_partition(marker,frame):
    q=projected_visibility(marker,frame)
    area=q["projected_area_px"]
    clear_ok=bool(q["front_facing"] and q["full_in_frame"] and area and frame["clear_pixels"]>=100 and frame["clear_pixels"]/area>=.8)
    return dict(full_projection=bool(q["front_facing"] and q["full_in_frame"]),
                clear_oracle_qualified=clear_ok,actual_qualified=q["qualified_visible"],
                any_visible=frame["visible_pixels"]>0)

def arm_frames(row,arm):
    fs=row["frames"]
    if arm=="front_2hz":return [f for f in fs if f["view"]=="front"]
    if arm=="cyclic_2hz":return [f for f in fs if f["view"]==selected_view(f["tick"])]
    if arm=="all_6hz":return fs
    raise ValueError(arm)

def summarize(rows):
    arms={}
    for arm in ARMS:
        scenes=[]
        for r in rows:
            frames=arm_frames(r,arm)
            if not frames:continue
            pos=r["marker"]["target_present"]
            got=[f for f in frames if f["report"] is not None];first=got[0] if got else None
            scenes.append(dict(seed=r["layout_seed"],kind=r["marker"]["marker_kind"],present=pos,nav_status=r["status"],
                captured_frames=len(frames),reports=len(got),
                full_projection=any(f["visibility"]["full_projection"] for f in frames),clear_qualified=any(f["visibility"]["clear_oracle_qualified"] for f in frames),
                actual_qualified=any(f["visibility"]["actual_qualified"] for f in frames),any_visible=any(f["visibility"]["any_visible"] for f in frames),
                qualified_frames=sum(f["visibility"]["actual_qualified"] for f in frames),
                qualified_report_frames=sum(f["visibility"]["actual_qualified"] and f["report"] is not None for f in frames),
                report=bool(got),first_report_tick=first["tick"] if first else None,first_report_view=first["view"] if first else None,
                first_error=first["error"] if first else None))
        p=[x for x in scenes if x["present"]];n=[x for x in scenes if not x["present"]]
        reports=sum(x["report"] for x in p);false=sum(x["report"] for x in n);err=[x["first_error"] for x in p if x["first_error"] is not None]
        arms[arm]=dict(scenes=len(scenes),present=len(p),absent=len(n),report_present=reports,report_absent=false,
            report_present_wilson95=wilson(reports,len(p)) if p else None,report_absent_wilson95=wilson(false,len(n)) if n else None,
            captured_frames=sum(x["captured_frames"] for x in scenes),present_frames=sum(x["captured_frames"] for x in p),
            absent_frames=sum(x["captured_frames"] for x in n),absent_reports=sum(x["reports"] for x in n),
            full_projection_scenes=sum(x["full_projection"] for x in p),clear_qualified_scenes=sum(x["clear_qualified"] for x in p),
            actual_qualified_scenes=sum(x["actual_qualified"] for x in p),any_visible_scenes=sum(x["any_visible"] for x in p),
            qualified_frames=sum(x["qualified_frames"] for x in p),qualified_report_frames=sum(x["qualified_report_frames"] for x in p),
            joint_report_goal=sum(x["report"] and x["nav_status"]=="REACHED" for x in p),
            relative_position_error_m=describe([x["relative"]["position_error_m"] for x in err]),
            world_xy_error_m=describe([x["world_xy_error_m"] for x in err]),offline_exact_pose_world_xy_error_m=describe([x["offline_exact_pose_world_xy_error_m"] for x in err]),
            scene_receipts=scenes)
    return arms

def old_visibility(rows):
    """Recompute v168 full projection, obstacle-hidden and actual visibility."""
    out=[]
    for r in rows:
        if not r["marker"]["target_present"]:continue
        labels=[visibility_partition(r["marker"],f) for f in r["frames"]]
        out.append(dict(seed=r["layout_seed"],kind=r["marker"]["marker_kind"],nav_status=r["status"],
          counts={k:sum(x[k] for x in labels) for k in ("full_projection","clear_oracle_qualified","actual_qualified","any_visible")}))
    return dict(scenes=out,totals={k:sum(x["counts"][k]>0 for x in out) for k in ("full_projection","clear_oracle_qualified","actual_qualified","any_visible")})

def static_summary(rows):
    p=[r for r in rows if r["marker"]["target_present"]]
    return dict(positive_scenes=len(p),grid_goal_feasible=sum(r["direct_grid_path_m"] is not None for r in p),
        candidate_scenes=sum(bool(r["candidates"]) for r in p),geometry_candidate_scenes=sum(r["analytic_clear_candidates"]>0 for r in p),
        actual_qualified_scenes=sum(any(c["visibility"]["actual_qualified"] and c["numeric_valid"] and not c["native_obstacle_contact"] for c in r["candidates"]) for r in p),
        actual_report_scenes=sum(any(c["report"] is not None and c["numeric_valid"] and not c["native_obstacle_contact"] for c in r["candidates"]) for r in p),
        obstacle_contact_static_candidates=sum(c["native_obstacle_contact"] for r in p for c in r["candidates"]),
        valid_static_candidates=sum(c["numeric_valid"] for r in p for c in r["candidates"]),
        actual_rgb_renders=sum(len(r["candidates"]) for r in p),actual_segmentation_renders=2*sum(len(r["candidates"]) for r in p),
        dynamics_steps=0)

def read(path):return json.loads(gzip.open(path,"rt").read())
