# SPDX-License-Identifier: Apache-2.0
"""Evaluator-only re-render of archived occluded v183 receipts at saved base poses.

Actual v183 RGB and segmentation hashes are checked first. Reconstructed static
robot uses the exact archived root (including roll/pitch) and default joints.
No new physical rollout, and no exact full-state replay is claimed. Alternative
views and hidden-panel counts are diagnostic only, never provided to a mission.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from training_public.nav_frontier_diagnose_v175 import read, save
from training_public.nav_v01 import NAMES, DEFAULT
from training_public.rescue_task_v182 import make_model, GATE
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import H, W, sha
from benchmark.fetch_assets import ensure_assets


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(r, d, ids, camera, opt, det):
    r.disable_segmentation_rendering()
    r.update_scene(d, camera=camera, scene_option=opt)
    image = r.render().copy()
    dr = det.detect(image, "full")
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=camera, scene_option=opt)
    seg = r.render().copy()
    mask = np.isin(seg[..., 0], ids) & (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
    return image, mask, dr


def opt(clear=False):
    o = mj.MjvOption()
    o.geomgroup[:] = 1
    o.geomgroup[3] = 0
    if clear:
        o.geomgroup[5] = 0
    o.sitegroup[:] = 0
    return o


def station_before_capture(transitions,tick):
    # On a capture tick, the state may switch AFTER observing that frame. An
    # image is not captured on a transition entering SCAN (enter==tick).
    # Use the most recent transition before the image, with chronological
    # ordering retained on equal-tick transitions.
    return next(e["station"] for e in reversed(transitions) if e["tick"]<tick)


def diagnostic(job):
    cache, base, out, row, label = job
    cache, base, out = Path(cache), Path(base), Path(out)
    cv2.setNumThreads(1)
    seed = row["seed"]
    fn = base / row["archive"]
    assert sha_file(fn) == row["archive_sha256"]
    m, _, _, meta = make_model(cache, seed, f"visibility_{label}")
    d = mj.MjData(m)
    d.qpos[[m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in NAMES]] = DEFAULT
    ids = np.asarray([mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name) for name in meta["target_geoms"]])
    det = Detector(); r = mj.Renderer(m, H, W); visible_opt, clear_opt = opt(), opt(True)
    rows, masks = [], []
    transition = sorted([t["event"] for t in row["transitions"] if t["event"]["kind"] == "transition"], key=lambda e: e["tick"])
    with np.load(fn, allow_pickle=False) as z:
        roots, originals, actual_masks = z["roots"], z["rgb"], z["mask"]
        assert len(originals) == len(actual_masks) == len(row["frames"])
        try:
            for i, frame in enumerate(row["frames"]):
                tick = frame["tick"]; view = frame["view"]
                rgb, am = originals[i], actual_masks[i]
                assert sha(rgb) == frame["rgb_sha"] and sha(am) == frame["mask_sha"] and int(am.sum()) == frame["board_pixels"]
                measured = det.detect(rgb, "full")
                assert gate_accept(measured, GATE) == (frame["report"] is not None)
                root = roots[roots[:, 0] == tick * 5]
                assert root.shape == (1, 14)
                d.qpos[:7] = root[0, 1:8]
                mj.mj_forward(m, d)
                station = station_before_capture(transition,tick)
                alternative = []
                selected_iou = None
                for v in range(3):
                    camera = f"mission_cam_{v}"
                    image, mask, dr = render(r, d, ids, camera, visible_opt, det)
                    clear_im, clear_mask, clear_det = render(r, d, ids, camera, clear_opt, det)
                    inter = int((mask & am).sum()); union = int((mask | am).sum())
                    if v == view:
                        selected_iou = float(inter / union) if union else 1.
                    alternative.append(dict(view=v, replay_mask_pixels=int(mask.sum()),
                        clear_mask_pixels=int(clear_mask.sum()), visible_fraction=float(mask.sum() / max(1, clear_mask.sum())),
                        replay_rgb_sha=sha(image), replay_mask_sha=sha(mask),
                        clear_rgb_sha=sha(clear_im), clear_mask_sha=sha(clear_mask),
                        replay_gate=bool(gate_accept(dr, GATE)), clear_gate=bool(gate_accept(clear_det, GATE)),
                        replay_ids=dr["detected_ids"], clear_ids=clear_det["detected_ids"]))
                    masks.append([mask, clear_mask])
                    # RGB archived only for first seed of each prior split? Avoid
                    # bulky duplication; preserve all native masks, RGB receipts,
                    # deterministic regeneration and original archive indices.
                assert selected_iou is not None
                selected = alternative[view]
                # Operational distinction based on panel-hidden same reconstructed root,
                # not on the detector's current report. Report when replay differs.
                if frame["report"] is not None:
                    label_failure = "accepted"
                elif selected_iou < .90:
                    label_failure = "static_reconstruction_mismatch"
                elif selected["clear_mask_pixels"] == 0:
                    label_failure = "fov_or_self_visibility"
                elif selected["clear_gate"] and not selected["replay_gate"]:
                    label_failure = "panel_necessary_for_gate_failure"
                elif selected["visible_fraction"] < .8:
                    label_failure = "partial_panel_visibility"
                elif measured["pose"] is None:
                    label_failure = "decoded_pose_missing_despite_pixels"
                else:
                    label_failure = "frozen_gate_rejection"
                rows.append(dict(archive_index=i,tick=tick,station=station,selected_view=view,
                    archive_rgb_sha=frame["rgb_sha"],archive_mask_sha=frame["mask_sha"],
                    actual_board_pixels=int(am.sum()),actual_detected_ids=measured["detected_ids"],
                    actual_pose=measured["pose"],actual_report=bool(frame["report"]),
                    reconstructed_actual_selected_iou=selected_iou,classification=label_failure,
                    alternatives=alternative))
        finally:
            r.close()
    archive = out / f"visibility_{label}_{seed}.npz"
    np.savez_compressed(archive, masks=np.asarray(masks, dtype=bool).reshape(len(rows),3,2,H,W))
    return dict(seed=seed,label=label,source_path=fn.name,source_archive_sha256=row["archive_sha256"],
        scope="static reconstructed archived root pose and default joints; exact camera transform but not full physical state",
        actual_rgb_frames_reused=len(rows),new_render_rgb=6*len(rows),new_render_segmentation=6*len(rows),native_steps=0,
        output_archive=archive.name,output_archive_sha256=sha_file(archive),frames=rows)


def summarize(results):
    from collections import Counter
    frames=[f for row in results for f in row["frames"]]
    summary=dict(old_rows=len(results),true_archived_frames=len(frames),
        new_render_rgb=sum(r["new_render_rgb"] for r in results),new_render_segmentation=sum(r["new_render_segmentation"] for r in results),native_steps=0,
        categories=dict(Counter(f["classification"] for f in frames)),
        selected_reconstruction_iou_min=min(f["reconstructed_actual_selected_iou"] for f in frames),
        selected_reconstruction_iou_ge90=sum(f["reconstructed_actual_selected_iou"]>=.90 for f in frames),
        alternate_camera_gate_opportunity=sum(not f["actual_report"] and any(z["view"]!=f["selected_view"] and z["replay_gate"] for z in f["alternatives"]) for f in frames),
        scenes=[dict(seed=r["seed"],label=r["label"],frames=len(r["frames"]),
                    stations={str(s):dict(actual_accepted=sum(f["actual_report"] for f in r["frames"] if f["station"]==s),
                         any_actual_camera_gate=sum(any(z["replay_gate"] for z in f["alternatives"]) for f in r["frames"] if f["station"]==s),
                         hidden_panel_gate=sum(any(z["clear_gate"] for z in f["alternatives"]) for f in r["frames"] if f["station"]==s))
                         for s in sorted(set(f["station"] for f in r["frames"]))}) for r in results])
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(); a.cache=ensure_assets(a.cache); a.out.mkdir(exist_ok=True, parents=True)
    root=Path(__file__).resolve().parents[1] / "evidence"
    jobs=[]
    for name,split,label in (("rescue_mission_v183","development","dev"),
                              ("rescue_mission_v183","test","old_test"),
                              ("rescue_mission_align_v183","development","old_align")):
        base=root/name
        if not base.exists():
            # Align branch archive is named rescue_mission_v183_align in some
            # prior reports. Use exact repository path resolved during run.
            base=root/"rescue_mission_v183_align"
        if not (base/f"{split}_rows.json.gz").exists():
            raise FileNotFoundError(base/f"{split}_rows.json.gz")
        for row in read(base/f"{split}_rows.json.gz"):
            if row["mode"]=="adaptive" and row["kind"]=="occluded":
                jobs.append((str(a.cache.resolve()),str(base.resolve()),str(a.out.resolve()),row,label))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(diagnostic,jobs))
    save(a.out/"rows.json.gz",results)
    summary=summarize(results)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
