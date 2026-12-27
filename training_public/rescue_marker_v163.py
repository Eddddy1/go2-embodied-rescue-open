# SPDX-License-Identifier: Apache-2.0
"""Static native MuJoCo visual rescue-marker benchmark, not a person detector.

Detector input: RGB frame and fixed calibrated virtual camera intrinsics.
Segmentation and true pose are generated only for offline evaluation.
No dynamics, navigation control, person identification or hardware claim.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import cv2
import mujoco as mj
from PIL import Image

from training_public.rescue_marker_contract import W,H,FOV,SIDE,TARGET_ID,FRAMES,dictionary,intrinsics,sha
FAMILIES=("near","far","oblique","occluded","distractor","pattern")
SPLITS={"development":(16300,2),"calibration":(16400,4),"test":(16500,8),"negative_stress":(16580,8)}
def fmt(v):return " ".join(f"{float(x):.12g}" for x in v)

def camera_axes(yaw):
    front=np.array([math.cos(yaw),math.sin(yaw),0.])
    right=np.array([math.sin(yaw),-math.cos(yaw),0.]);up=np.array([0.,0.,1.])
    return front,right,up

def board_geometry(world,prefix,center,yaw,code,side=SIDE):
    front,right,up=camera_axes(yaw)
    normal=-front
    # Thin backing with a generous white quiet zone. The actual visible tag
    # consists of native, discrete black/white tile solids, not pasted pixels.
    backing=center-normal*.005
    axes=fmt(np.r_[right,up])
    world.append(f'<geom name="{prefix}_back" type="box" pos="{fmt(backing)}" xyaxes="{axes}" size="{side*.64} {side*.64} .003" material="paper" contype="0" conaffinity="0"/>')
    cell=side/6;names=[]
    for row in range(6):
        for col in range(6):
            pos=center+right*((col-2.5)*cell)+up*((2.5-row)*cell)
            n=f"{prefix}_tile_{row}_{col}";names.append(n)
            mat="paper" if code[row,col] else "ink"
            world.append(f'<geom name="{n}" type="box" pos="{fmt(pos)}" xyaxes="{axes}" size="{cell/2} {cell/2} .002" material="{mat}" contype="0" conaffinity="0"/>')
    return center+normal*.002,names

def make_scene(seed,family):
    if family not in (*FAMILIES,"lookalike"):raise ValueError(family)
    rng=np.random.default_rng(seed)
    distance={"near":(.85,1.35),"far":(2.0,3.1),"oblique":(1.05,1.9),"occluded":(1.1,2.1),"distractor":(1.,2.5),"pattern":(1.,2.5),"lookalike":(.8,2.1)}[family]
    d=float(rng.uniform(*distance));cam0=np.array([.22,0.,.40])
    target_center=cam0+np.array([d,rng.uniform(-.22,.22)*d,rng.uniform(-.05,.11)])
    angle=float(rng.uniform(-.28,.28))
    if family=="oblique":angle=float(rng.choice([-1,1])*rng.uniform(.78,1.10))
    # Dim light strata are deterministic but span all families.
    brightness=float(rng.uniform(.42,1.0))
    dim=bool(seed%4==1)
    if dim:brightness*=.30
    world=[f'<light pos="0 0 2" dir="1 0 -.2" directional="true" diffuse="{fmt([brightness]*3)}" specular="0 0 0"/>',
           '<geom name="floor" type="plane" size="10 10 .1" rgba=".35 .34 .31 1"/>',
           f'<geom name="backwall" type="box" pos="{d+1.25} 0 1" size=".05 3 1" rgba=".33 .31 .27 1"/>']
    for i in range(10):
        # Low debris and background clutter; no dynamics or collision claims.
        pos=[.65+rng.uniform(0,d+.7),rng.choice([-1,1])*rng.uniform(.55,1.5),rng.uniform(.03,.10)]
        size=[rng.uniform(.045,.14),rng.uniform(.04,.12),rng.uniform(.035,.09)]
        gray=rng.uniform(.25,.48)
        world.append(f'<geom name="debris_{i}" type="box" pos="{fmt(pos)}" size="{fmt(size)}" euler="0 0 {rng.uniform(-180,180)}" rgba="{gray} {gray*.9} {gray*.82} 1"/>')
    for k in range(FRAMES):
        cp=cam0+np.array([0.,(k-1)*.035,rng.uniform(-.012,.012)])
        yaw=(k-1)*.035+rng.uniform(-.009,.009)
        f,rr,up=camera_axes(yaw)
        world.append(f'<camera name="beacon_cam_{k}" pos="{fmt(cp)}" xyaxes="{fmt(np.r_[rr,up])}" fovy="{FOV}"/>')
    present=family not in ("distractor","pattern","lookalike")
    face=None;names=[]
    if present:
        face,names=board_geometry(world,"target",target_center,angle,cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6))
    # Real other dictionary ID, including absent-target negatives.
    if family not in ("pattern","lookalike"):
        other_center=target_center.copy()
        if present:other_center[1]+=rng.choice([-1,1])*(.44+.05*d)
        board_geometry(world,"other",other_center,angle*.35,cv2.aruco.generateImageMarker(dictionary(),23,6))
    else:
        if family=="lookalike":
            code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6).copy()
            # Intentionally near the rescue code but not that code; these
            # are separate held-out non-target visual patterns, not damaged
            # genuine beacons. Declared before observing independent test.
            k=int(rng.integers(16));row,col=1+k//4,1+k%4;code[row,col]=255-code[row,col]
        else:code=np.zeros((6,6),np.uint8);code[1:5,1:5]=rng.integers(0,2,(4,4))*255
        board_geometry(world,"pattern",target_center,angle*.35,code)
    occ=None
    if family=="occluded":
        # Panel placed at 80% of camera-target distance, sized to occlude
        # part or all of the projected tag. Geometry group 5 is disabled
        # only during the evaluator's counterfactual clear segmentation.
        fraction=float(rng.uniform(.21,1.15))
        panel_center=cam0+.8*(target_center-cam0)
        half=.8*SIDE*fraction/2
        panel_center[1]+=.8*SIDE/2-half
        world.append(f'<geom name="occluder" group="5" type="box" pos="{fmt(panel_center)}" size=".018 {half} {.8*SIDE*.68}" rgba=".34 .30 .24 1"/>')
        occ=fraction
    xml='<mujoco model="rescue_marker_static"><compiler angle="degree"/><visual><global offwidth="320" offheight="240"/><headlight ambient="'+fmt([.24*brightness]*3)+'" diffuse="'+fmt([.35*brightness]*3)+'" specular="0 0 0"/></visual><asset><material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset><worldbody>'+''.join(world)+'</worldbody></mujoco>'
    return xml,dict(seed=seed,family=family,target_present=present,true_face_world=None if face is None else face.tolist(),
        target_geoms=names,marker_side=SIDE,scene_xml_sha=hashlib.sha256(xml.encode()).hexdigest(),distance_sample=d,board_yaw=angle,brightness=brightness,dim=dim,occluder_fraction_param=occ)

def render_scene(seed,family):
    xml,meta=make_scene(seed,family);m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);mj.mj_forward(m,d)
    r=mj.Renderer(m,H,W);rgb_all=[];vis_all=[];clear_all=[];rows=[]
    opt=mj.MjvOption();clear_opt=mj.MjvOption();clear_opt.geomgroup[5]=0
    # MuJoCo defaults groups 0-2 visible and disables visual group 5.
    opt.geomgroup[:]=1;clear_opt.geomgroup[:]=1;clear_opt.geomgroup[5]=0
    ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in meta["target_geoms"]],int)
    assert (ids>=0).all()
    try:
        for k in range(FRAMES):
            camera=f"beacon_cam_{k}";cid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,camera)
            r.disable_segmentation_rendering();r.update_scene(d,camera=camera,scene_option=opt)
            rgb=r.render().copy()
            r.enable_segmentation_rendering();r.update_scene(d,camera=camera,scene_option=opt)
            seg=r.render().copy()
            mask=np.isin(seg[...,0],ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
            r.update_scene(d,camera=camera,scene_option=clear_opt)
            clear_seg=r.render().copy()
            clear=np.isin(clear_seg[...,0],ids)&(clear_seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
            count=int(mask.sum());den=int(clear.sum());ratio=min(1.,count/den) if den else 0.
            # Offline camera truth only. MuJoCo camera local +x right,+y up,-z front.
            R=d.cam_xmat[cid].reshape(3,3);pos=d.cam_xpos[cid].copy()
            if meta["target_present"]:
                local=R.T@(np.asarray(meta["true_face_world"])-pos)
                true=np.array([local[0],-local[1],-local[2]])
                true=true.tolist()
            else:true=None
            rows.append(dict(frame=k,camera_pos=pos.tolist(),camera_rotation=R.tolist(),truth_cv_m=true,
                visible_pixels=count,clear_pixels=den,visible_fraction=ratio,any_visible=count>0,
                mostly_visible=bool(count>=100 and ratio>=.8),rgb_sha=sha(rgb),mask_sha=sha(mask),clear_sha=sha(clear)))
            rgb_all.append(rgb);vis_all.append(mask);clear_all.append(clear)
    finally:r.close()
    meta["frames"]=rows
    return meta,np.asarray(rgb_all),np.asarray(vis_all),np.asarray(clear_all)

def generate(split,out):
    base,n=SPLITS[split];out.mkdir(parents=True,exist_ok=True)
    receipts=[];rb=[];mb=[];cb=[]
    families=("lookalike",) if split=="negative_stress" else FAMILIES
    for j,f in enumerate(families):
        for k in range(n):
            seed=base+j*10+k
            rec,r,m,c=render_scene(seed,f)
            receipts.append(rec);rb.append(r);mb.append(m);cb.append(c)
            if len(rb)==8 or (j==len(families)-1 and k==n-1):
                path=out/f"{split}_{(len(receipts)-1)//8:02d}.npz"
                np.savez_compressed(path,rgb=np.asarray(rb),visible_mask=np.asarray(mb),clear_mask=np.asarray(cb),
                    seeds=np.asarray([x["seed"] for x in receipts[-len(rb):]],np.int64))
                for i,x in enumerate(receipts[-len(rb):]):x.update(shard=path.name,shard_index=i)
                rb=[];mb=[];cb=[]
            print(split,seed,f,[x["visible_pixels"] for x in rec["frames"]],flush=True)
    (out/f"{split}_scene_receipts.json").write_text(json.dumps(dict(split=split,scenes=receipts,frames=len(receipts)*FRAMES,
        native_rgb_renders=len(receipts)*FRAMES,native_segmentation_renders=2*len(receipts)*FRAMES,
        dynamics_steps=0,opencv_version=cv2.__version__,mujoco_version=mj.__version__,intrinsics=intrinsics().tolist()),indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("--split",choices=list(SPLITS),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    generate(a.split,a.out)
if __name__=="__main__":main()
