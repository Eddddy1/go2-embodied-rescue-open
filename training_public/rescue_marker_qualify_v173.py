# SPDX-License-Identifier: Apache-2.0
"""Scene-separated qualification of virtual instrumented-marker reports.
Only detector output and causal selected-view history enter the report/scheduler.
Offline truth is used after a choice, solely for evaluation.
"""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from training_public.rescue_marker_motion_report_v168 import locked_gates,describe
from training_public.rescue_marker_detector_v164 import wilson,RAW_GATE
from training_public.rescue_marker_pan_report_v171 import DIRECTIONS,selected_view

BASELINE=locked_gates()["full_locked"]|{"max_rms_per_side":None}
RAW=RAW_GATE|{"max_rms_per_side":None}
GRID=[dict(min_side_px=s,max_rms_px=r,min_border_px=2.,max_rms_per_side=z)
      for s in (0.,8.,12.,16.) for r in (.25,.50,.75,1.,1.5) for z in (None,.02,.04)]
def gate_accept(det,gate):
    """Gate accepts only RGB-derived unique, positive-depth pose receipt."""
    p=det.get("pose")
    if p is None:return False
    if int(det.get("target_count",0))!=1:return False
    a=p["min_side_px"];r=p["reprojection_rms_px"];b=p["border_margin_px"]
    if not np.isfinite([a,r,b]).all() or a<=0:return False
    q=gate.get("max_rms_per_side")
    return bool(a>=gate["min_side_px"] and r<=gate["max_rms_px"] and b>=gate["min_border_px"] and (q is None or r/a<=q))
def choose_frames(row,scheduler,gate):
    """One frame per time tick, causal revisit triggered only by prior selected raw detection.
    Metadata of other views is never read before choosing. Same-tick all arm is an explicit extra budget comparison.
    """
    frames=row["frames"]
    if scheduler=="all":return [(f,"three_views_extra") for f in frames]
    if scheduler=="front":return [(f,"fixed_front") for f in frames if f["view"]=="front"]
    # Index by tick/view, then choose only one image from each tick.
    by={(f["tick"],f["view"]):f for f in frames}
    ticks=sorted({f["tick"] for f in frames});out=[];prev=None;repeated=False;reported=False
    for t in ticks:
        view=selected_view(t);reason="cyclic"
        if scheduler=="revisit" and prev is not None and not repeated and not reported:
            # Previous actually chosen frame, never unchosen views or current/future detections.
            if gate_accept(prev["raw_detection"],RAW) and not gate_accept(prev["raw_detection"],gate):
                view=prev["view"];reason="prior_raw_rejected_revisit"
        f=by[t,view]
        out.append((f,reason));repeated=reason=="prior_raw_rejected_revisit";prev=f
        reported=reported or gate_accept(f["raw_detection"],gate)
    return out
def static_frames(row):return [(f,"static_fixed_sample") for f in row["frames"]]

def per_scene(rows,gate,scheduler,static=False,include_trace=True):
    result=[]
    for row in rows:
        chosen=static_frames(row) if static else choose_frames(row,scheduler,gate)
        accepted=[(f,reason) for f,reason in chosen if gate_accept(f["raw_detection"],gate)]
        first=accepted[0][0] if accepted else None
        target=bool(row["marker"]["target_present"])
        q=dict(seed=row["layout_seed"],kind=row["marker"]["marker_kind"],present=target,
               physical_status=None if static else row["status"],frames=len(chosen),accepted_frames=len(accepted),
               report=bool(accepted),actual_qualified=any(f["visibility"]["actual_qualified"] for f,_ in chosen),
               qualified_frames=sum(f["visibility"]["actual_qualified"] for f,_ in chosen),
               board_qualified=any(f.get("board_visibility",{}).get("actual_qualified",False) for f,_ in chosen) if static else None,
               raw_pose_available=any(gate_accept(f["raw_detection"],RAW) for f,_ in chosen),
               first_tick=first["tick"] if first else None,first_view=first["view"] if first else None,
               first_error=first.get("raw_error") if first and target else None,
               revisits=sum(reason=="prior_raw_rejected_revisit" for f,reason in chosen))
        if include_trace:
            q["selection_trace"]=[dict(tick=f["tick"],view=f["view"],reason=why,
                 current_raw=gate_accept(f["raw_detection"],RAW),current_accepted=gate_accept(f["raw_detection"],gate),
                 rgb_sha=f["rgb_sha"]) for f,why in chosen]
        result.append(q)
    return result

def metrics(rows,gate,scheduler="cyclic",static=False,include_trace=True):
    rec=per_scene(rows,gate,scheduler,static,include_trace)
    pos=[x for x in rec if x["present"]];neg=[x for x in rec if not x["present"]]
    err=[x["first_error"] for x in pos if x["first_error"] is not None]
    rp=sum(x["report"] for x in pos);rn=sum(x["report"] for x in neg)
    return dict(present=len(pos),absent=len(neg),report_present=rp,report_absent=rn,
        present_wilson95=wilson(rp,len(pos)) if pos else None,absent_wilson95=wilson(rn,len(neg)) if neg else None,
        raw_pose_present=sum(x["raw_pose_available"] for x in pos),raw_pose_absent=sum(x["raw_pose_available"] for x in neg),
        actual_qualified_present=sum(x["actual_qualified"] for x in pos),qualified_frames=sum(x["qualified_frames"] for x in pos),
        negative_board_qualified=sum(bool(x["board_qualified"]) for x in neg) if static else None,
        captured_frames=sum(x["frames"] for x in rec),present_frames=sum(x["frames"] for x in pos),
        absent_frames=sum(x["frames"] for x in neg),present_accepted_frames=sum(x["accepted_frames"] for x in pos),
        absent_accepted_frames=sum(x["accepted_frames"] for x in neg),revisits=sum(x["revisits"] for x in rec),
        joint_report_goal=None if static else sum(x["report"] and x["physical_status"]=="REACHED" for x in pos),
        relative_position_error_m=describe([x["relative"]["position_error_m"] for x in err]),
        relative_bearing_error_deg=describe([x["relative"]["bearing_error_deg"] for x in err]),
        world_xy_error_m=None if static else describe([x["world_xy_error_m"] for x in err]),
        offline_exact_world_xy_error_m=None if static else describe([x["offline_exact_pose_world_xy_error_m"] for x in err]),
        scene_receipts=rec)

def criterion(dm,sm):
    """Original v165 relative and bearing limits, plus dynamic world report limit.
    Independent scenes, calibration only. Zero false in both cohorts is not a safety proof.
    """
    fail=[]
    for label,m in (("dynamic",dm),("static",sm)):
        if m["absent"]<4:fail.append(label+"_negative_sample")
        if m["report_absent"]:fail.append(label+"_false_scene")
        if m["relative_position_error_m"]["n"]<3:fail.append(label+"_positive_sample")
        elif m["relative_position_error_m"]["p95"]>.20 or m["relative_bearing_error_deg"]["p95"]>5.:fail.append(label+"_relative_error")
    if dm["world_xy_error_m"]["n"]<3:fail.append("world_sample")
    elif dm["world_xy_error_m"]["p95"]>.20:fail.append("world_error")
    return fail

def read(path):return json.loads(gzip.open(path,"rt").read())
def cal(path):
    dynamic=read(path/"cal_dynamic.json.gz");static=read(path/"cal_static.json.gz")
    result=[]
    for i,g in enumerate(GRID):
        d=metrics(dynamic,g,include_trace=False);s=metrics(static,g,static=True,include_trace=False)
        fail=criterion(d,s)
        result.append(dict(grid_index=i,gate=g,fail=fail,dynamic={k:v for k,v in d.items() if k!="scene_receipts"},
            static={k:v for k,v in s.items() if k!="scene_receipts"}))
    eligible=[x for x in result if not x["fail"]]
    eligible.sort(key=lambda x:(-x["dynamic"]["report_present"],-x["static"]["report_present"],
        x["dynamic"]["relative_position_error_m"]["p95"],x["static"]["relative_position_error_m"]["p95"],
        x["gate"]["max_rms_px"],-x["gate"]["min_side_px"],x["grid_index"]))
    best=eligible[0] if eligible else None;g=best["gate"] if best else BASELINE
    dc=metrics(dynamic,g);dr=metrics(dynamic,g,"revisit");sc=metrics(static,g,static=True)
    oldr={x["seed"] for x in dc["scene_receipts"] if x["present"] and x["report"]}
    newr={x["seed"] for x in dr["scene_receipts"] if x["present"] and x["report"]}
    sched="revisit" if best and not criterion(dr,sc) and oldr<newr else "cyclic"
    lock=dict(gate=g,eligible=bool(best),eligible_count=len(eligible),grid_count=len(GRID),
        selected_grid_index=None if best is None else best["grid_index"],selected_scheduler=sched,
        scheduler_rule="choose revisit only if strict superset of cyclic positive reports and all qualification criteria retained",
        cal_dynamic_seeds=[x["layout_seed"] for x in dynamic],cal_static_seeds=[x["layout_seed"] for x in static],
        calibration_input_sha256={name:hashlib.sha256((path/name).read_bytes()).hexdigest() for name in ("cal_dynamic.json.gz","cal_static.json.gz")},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (path/"calibration_grid.json").write_text(json.dumps(result,indent=2)+"\n")
    (path/"locked_candidate.json").write_text(json.dumps(lock,indent=2)+"\n")
    return lock

def evaluate(path,split,lock):
    d=read(path/f"{split}_dynamic.json.gz");s=read(path/f"{split}_static.json.gz");g=lock["gate"]
    arms={}
    for name,gate in (("baseline",BASELINE),("candidate",g),("raw",RAW)):
        for scheduler in ("front","cyclic","revisit","all"):
            arms[name+"_"+scheduler]=metrics(d,gate,scheduler)
    stat={name:metrics(s,gate,static=True) for name,gate in (("baseline",BASELINE),("candidate",g),("raw",RAW))}
    selected=arms["candidate_"+lock["selected_scheduler"]]
    base=arms["baseline_cyclic"]
    gain={r["seed"] for r in selected["scene_receipts"] if r["present"] and r["report"]}-{r["seed"] for r in base["scene_receipts"] if r["present"] and r["report"]}
    loss={r["seed"] for r in base["scene_receipts"] if r["present"] and r["report"]}-{r["seed"] for r in selected["scene_receipts"] if r["present"] and r["report"]}
    fail=criterion(selected,stat["candidate"])
    if not lock["eligible"]:fail.append("no_calibration_eligible")
    if len(gain)<=len(loss):fail.append("no_net_report_gain")
    if loss:fail.append("lost_baseline_report")
    return dict(split=split,lock_sha256=hashlib.sha256((path/"locked_candidate.json").read_bytes()).hexdigest(),lock=lock,
        selected_gain=sorted(gain),selected_loss=sorted(loss),qualification_fail=fail,
        dynamic_attempts=len(d),native_steps=sum(r["physics"]["native_steps"] for r in d),
        numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in d),
        dynamic_rgb_renders=sum(len(r["frames"]) for r in d),dynamic_segmentation_renders=2*sum(len(r["frames"]) for r in d),
        static_scenes=len(s),static_rgb_renders=sum(len(r["frames"]) for r in s),static_segmentation_renders=2*sum(len(r["frames"]) for r in s),
        status={k:sum(r["status"]==k for r in d) for k in sorted(set(r["status"] for r in d))},arms=arms,static=stat)

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--mode",choices=("calibrate","test"),required=True);a=p.parse_args()
    if a.mode=="calibrate":
        lock=cal(a.path);q=evaluate(a.path,"cal",lock)
    else:
        lock=json.loads((a.path/"locked_candidate.json").read_text())
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=lock["source_sha256"]:raise RuntimeError("calibration source changed")
        q=evaluate(a.path,"test",lock)
    name="cal" if a.mode=="calibrate" else "test"
    (a.path/f"{name}_evaluation.json.gz").write_bytes(gzip.compress((json.dumps(q,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    summary=q|{"arms":{k:{a:b for a,b in v.items() if a!="scene_receipts"} for k,v in q["arms"].items()},
      "static":{k:{a:b for a,b in v.items() if a!="scene_receipts"} for k,v in q["static"].items()}}
    (a.path/f"{name}_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
