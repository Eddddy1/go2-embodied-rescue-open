# SPDX-License-Identifier: Apache-2.0
"""Evaluator-only OOD failure attribution from actual selected RGB + mask archives.

Optional static panel-hidden reconstruction uses the exact recorded base pose,
default robot joints and all three calibrated cameras. No dynamic rerun, no
truth returned to runtime, no claim of exact whole-robot replay.
"""
import argparse,hashlib,json,multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from training_public.nav_frontier_diagnose_v175 import read,save
from training_public.nav_v01 import NAMES,DEFAULT
from training_public.rescue_fixture_ood_v190 import ood_model
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import H,W,sha
from training_public.rescue_task_v182 import GATE
from training_public.rescue_visibility_v184 import opt,render,station_before_capture
from benchmark.fetch_assets import ensure_assets


def station_events(row):
    return sorted([x["event"] for x in row["transitions"] if x["event"]["kind"]=="transition"],key=lambda e:e["tick"])


def classify(frame,det):
    if frame["report"] is not None:return "accepted"
    if frame["board_pixels"]==0:return "zero_board_pixels"
    if det["pose"] is None:return "visible_without_unique_pose"
    p=det["pose"]
    reasons=[]
    if p["min_side_px"]<GATE["min_side_px"]:reasons.append("side")
    if p["reprojection_rms_px"]>GATE["max_rms_px"]:reasons.append("rms")
    if p["border_margin_px"]<GATE["min_border_px"]:reasons.append("border")
    return "pose_gate_"+("+".join(reasons) if reasons else "other")


def audit_rows(data,rows):
    det=Detector();out=[]
    for row in rows:
        if row["mode"]!="frozen":continue
        path=data/row["archive"];assert hashlib.sha256(path.read_bytes()).hexdigest()==row["archive_sha256"]
        traces=[];trans=station_events(row)
        with np.load(path,allow_pickle=False) as z:
            for i,(f,img,mask) in enumerate(zip(row["frames"],z["rgb"],z["mask"])):
                assert sha(img)==f["rgb_sha"] and sha(mask)==f["mask_sha"] and int(mask.sum())==f["board_pixels"]
                q=det.detect(img,"full")
                assert bool(gate_accept(q,GATE))==(f["report"] is not None)
                traces.append(dict(index=i,tick=f["tick"],station=station_before_capture(trans,f["tick"]),
                     view=f["view"],pixels=f["board_pixels"],detected_ids=q["detected_ids"],rejected_quads=q["rejected_quads"],
                     pose=q["pose"],accepted=f["report"] is not None,reason=classify(f,q),rgb_sha=f["rgb_sha"]))
        accepted=[f for f in traces if f["accepted"]]
        physical=len({a["station"] for a in row["actual_arrivals"] if a["qualified"] and a["station"]<3})
        failure=None
        if row["meta"]["target_present"] and not row["strict_positive"]:
            if not row["returned"]:failure="physical_return"
            elif physical<3:failure="physical_station_coverage"
            elif not accepted:
                failure="no_initial_pose_visible" if any(f["pixels"] for f in traces) else "no_initial_visibility"
            elif row["active_extra_station"] is None:
                failure="single_view_no_active_point_or_budget"
            elif not any(a["qualified"] and a["station"]==row["active_extra_station"] for a in row["actual_arrivals"]):
                failure="active_goal_not_reached"
            else:failure="active_view_unverified"
        out.append(dict(seed=row["seed"],kind=row["kind"],group=row["group"],strict_positive=row["strict_positive"],
             target_present=row["meta"]["target_present"],actual_planned_arrivals=physical,returned=row["returned"],safe=row["safe"],
             first_accepted_index=accepted[0]["index"] if accepted else None,first_accepted_station=accepted[0]["station"] if accepted else None,
             accepted_frames=len(accepted),active_decisions=len(row["active_decisions"]),extra_station=row["active_extra_station"],
             selected_rgb=len(traces),failure=failure,categories=dict(Counter(f["reason"] for f in traces)),frames=traces))
    return out


def static_job(job):
    cache,data,out,row,aud=job;cache,data,out=Path(cache),Path(data),Path(out);cv2.setNumThreads(1)
    m,_,_,meta,_=ood_model(cache,row["seed"],"audit_static",row["group"])
    d=mj.MjData(m);d.qpos[[m.jnt_qposadr[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n)] for n in NAMES]]=DEFAULT
    ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["target_geoms"]])
    r=mj.Renderer(m,H,W);det=Detector();visible,clear=opt(),opt(True)
    # First+last selected frame in each station, all camera alternatives.
    chosen=[]
    for s in sorted(set(x["station"] for x in aud["frames"])):
        ff=[f for f in aud["frames"] if f["station"]==s]
        chosen.extend(sorted(set([ff[0]["index"],ff[-1]["index"]])))
    traces=[];masks=[]
    with np.load(data/row["archive"],allow_pickle=False) as z:
        roots=z["roots"];original_masks=z["mask"]
        try:
            for i in chosen:
                f=aud["frames"][i];root=roots[roots[:,0]==5*f["tick"]];assert root.shape==(1,14)
                d.qpos[:7]=root[0,1:8];mj.mj_forward(m,d)
                views=[];selected_iou=None
                for v in range(3):
                    camera=f"mission_cam_{v}"
                    im,mask,dd=render(r,d,ids,camera,visible,det)
                    cim,cm,cd=render(r,d,ids,camera,clear,det)
                    if v==f["view"]:
                        om=original_masks[i];union=int((mask|om).sum())
                        selected_iou=float((mask&om).sum()/union) if union else 1.
                    masks.append([mask,cm])
                    views.append(dict(view=v,actual_pixels=int(mask.sum()),hidden_panel_pixels=int(cm.sum()),actual_gate=bool(gate_accept(dd,GATE)),
                           hidden_panel_gate=bool(gate_accept(cd,GATE)),actual_rgb_sha=sha(im),hidden_rgb_sha=sha(cim),actual_mask_sha=sha(mask),hidden_mask_sha=sha(cm)))
                traces.append(dict(index=i,tick=f["tick"],station=f["station"],selected_view=f["view"],
                      selected_static_iou=selected_iou,actual_original_pixels=f["pixels"],views=views))
        finally:r.close()
    archive=out/f"static_{row['seed']}.npz"
    np.savez_compressed(archive,masks=np.asarray(masks,bool).reshape(len(traces),3,2,H,W))
    return dict(seed=row["seed"],kind=row["kind"],source_archive=row["archive"],source_archive_sha256=row["archive_sha256"],
       frames=traces,new_rgb=6*len(traces),new_segmentation=6*len(traces),native_steps=0,
       archive=archive.name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    cv2.setNumThreads(1);cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    rows=read(a.data/"diagnosis_rows.json.gz");aud=audit_rows(a.data,rows)
    jobs=[(str(cache.resolve()),str(a.data.resolve()),str(a.out.resolve()),next(r for r in rows if r["seed"]==v["seed"] and r["mode"]=="frozen"),v)
          for v in aud if v["failure"] is not None]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("spawn")) as pool:static=list(pool.map(static_job,jobs))
    save(a.out/"frame_audit.json.gz",aud);save(a.out/"static_audit.json.gz",static)
    q=dict(frozen_rows=len(aud),archived_rgb=sum(len(v["frames"]) for v in aud),positive_failures=dict(Counter(v["failure"] for v in aud if v["failure"] is not None)),
          static_failures=len(static),static_rgb=sum(x["new_rgb"] for x in static),static_segmentation=sum(x["new_segmentation"] for x in static),native_steps=0,
          minimum_reconstruction_iou=min((f["selected_static_iou"] for r in static for f in r["frames"]),default=None),
          failure_rows=[{k:v[k] for k in ("seed","kind","actual_planned_arrivals","returned","first_accepted_index","first_accepted_station","accepted_frames","active_decisions","extra_station","selected_rgb","failure","categories")} for v in aud if v["failure"] is not None])
    (a.out/"summary.json").write_text(json.dumps(q,indent=2)+"\n");print(json.dumps(q,indent=2),flush=True)

if __name__=="__main__":main()
