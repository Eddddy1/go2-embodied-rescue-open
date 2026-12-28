# SPDX-License-Identifier: Apache-2.0
"""Evaluator-only archived v192 failed-camera diagnosis, alternate yaw."""
import argparse,hashlib,json,math,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2,mujoco as mj,numpy as np
from training_public.nav_frontier_diagnose_v175 import read,save
from training_public.nav_v01 import NAMES,DEFAULT
from training_public.rescue_fixture_ood_v190 import ood_model
from training_public.rescue_marker_v163 import camera_axes
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_contract import H,W,sha
from training_public.rescue_task_v182 import ANGLES,GATE
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_ood_audit_v190 import audit_rows
from training_public.rescue_visibility_v184 import opt,render
from benchmark.fetch_assets import ensure_assets
YAW_DEG=(-135,-90,-45,0,45,90,135,180)

def static_job(job):
    cache,data,out,row,aud=job;cache,data,out=Path(cache),Path(data),Path(out);cv2.setNumThreads(1)
    m,_,_,meta,_=ood_model(cache,row["seed"],"v196_static",row["group"])
    d=mj.MjData(m);d.qpos[[m.jnt_qposadr[mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n)] for n in NAMES]]=DEFAULT
    ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["target_geoms"]])
    camera="mission_cam_0";cid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,camera)
    r=mj.Renderer(m,H,W);det=Detector();visible,clear=opt(),opt(True)
    chosen=[max(f["index"] for f in aud["frames"] if f["station"]==s) for s in sorted(set(f["station"] for f in aud["frames"]))]
    traces=[];masks=[]
    def set_yaw(angle):
        front,right,up=camera_axes(angle);q=np.empty(4)
        mj.mju_mat2Quat(q,np.stack([right,up,-front],axis=1).reshape(9));m.cam_quat[cid]=q;mj.mj_forward(m,d)
    with np.load(data/row["archive"],allow_pickle=False) as z:
        roots=z["roots"];original_masks=z["mask"]
        try:
            for i in chosen:
                f=aud["frames"][i];root=roots[roots[:,0]==5*f["tick"]];assert root.shape==(1,14)
                d.qpos[:7]=root[0,1:8];set_yaw(ANGLES[f["view"]])
                image,mask,raw=render(r,d,ids,camera,visible,det);om=original_masks[i];union=int((mask|om).sum());iou=float((mask&om).sum()/union) if union else 1.
                selected=dict(mask_sha=sha(mask),rgb_sha=sha(image),pixels=int(mask.sum()),iou=iou);vs=[];masks.append(mask)
                for angle in YAW_DEG:
                    set_yaw(math.radians(angle))
                    im,vm,dd=render(r,d,ids,camera,visible,det);cim,cm,cd=render(r,d,ids,camera,clear,det)
                    vs.append(dict(yaw_deg=angle,actual_pixels=int(vm.sum()),hidden_panel_pixels=int(cm.sum()),
                      actual_gate=bool(gate_accept(dd,GATE)),hidden_panel_gate=bool(gate_accept(cd,GATE)),
                      actual_ids=dd["detected_ids"],actual_pose=dd["pose"],actual_rgb_sha=sha(im),hidden_rgb_sha=sha(cim),
                      actual_mask_sha=sha(vm),hidden_mask_sha=sha(cm)));masks.extend((vm,cm))
                traces.append(dict(index=i,tick=f["tick"],station=f["station"],selected_view=f["view"],actual_original_pixels=f["pixels"],static_original=selected,yaw_alternatives=vs))
        finally:r.close()
    archive=out/f"static_yaw_{row['seed']}.npz"
    np.savez_compressed(archive,masks=np.asarray(masks,bool).reshape(len(traces),1+2*len(YAW_DEG),H,W))
    return dict(seed=row["seed"],kind=row["kind"],source_archive=row["archive"],source_archive_sha256=row["archive_sha256"],
       frames=traces,new_rgb=17*len(traces),new_segmentation=17*len(traces),native_steps=0,archive=archive.name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    cv2.setNumThreads(1);cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    rows=[r for r in read(a.data/"test_rows.json.gz") if r["mode"]=="candidate" and r["group"]=="ood_test"]
    aud=audit_rows(a.data,[r|{"mode":"frozen"} for r in rows])
    jobs=[(str(cache.resolve()),str(a.data.resolve()),str(a.out.resolve()),next(r for r in rows if r["seed"]==v["seed"]),v) for v in aud if v["failure"] is not None]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("spawn")) as pool:static=list(pool.map(static_job,jobs))
    save(a.out/"archive_audit.json.gz",aud);save(a.out/"static_yaw.json.gz",static)
    q=dict(source="v192 independent OOD budget candidate; historical diagnosis, not new holdout",
          archived_rows=len(aud),archived_actual_rgb=sum(len(v["frames"]) for v in aud),failed_positive_rows=len(static),
          new_static_rgb=sum(r["new_rgb"] for r in static),new_static_segmentation=sum(r["new_segmentation"] for r in static),
          new_native_steps=0,minimum_static_selected_iou=min(f["static_original"]["iou"] for r in static for f in r["frames"]),
          failure_rows=[dict(seed=r["seed"],kind=r["kind"],failure=next(v["failure"] for v in aud if v["seed"]==r["seed"]),
              stations=[dict(station=f["station"],selected_actual_pixels=f["actual_original_pixels"],
                 any_actual_yaw_gate=any(x["actual_gate"] for x in f["yaw_alternatives"]),any_hidden_panel_yaw_gate=any(x["hidden_panel_gate"] for x in f["yaw_alternatives"]),
                 max_actual_yaw_pixels=max(x["actual_pixels"] for x in f["yaw_alternatives"]),max_hidden_panel_yaw_pixels=max(x["hidden_panel_pixels"] for x in f["yaw_alternatives"])) for f in r["frames"]]) for r in static])
    (a.out/"summary.json").write_text(json.dumps(q,indent=2)+"\n");print(json.dumps(q,indent=2),flush=True)
if __name__=="__main__":main()
