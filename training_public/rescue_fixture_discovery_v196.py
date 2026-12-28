# SPDX-License-Identifier: Apache-2.0
"""Explicit held-out geometry and synthetic estimated-odometry sensitivity strata.

The civilian task is pairwise verification of a virtual instrumented rescue
marker; visual panels are noncolliding, not sensed in range. Scenarios are
evaluated on unchanged flat native physics and mission stations, not rubble,
human search, real sensors or real robot. Scene truth appears only in model
generation/evaluation, never in mission runtime.
"""
import math
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from training_public import nav_v01 as old, nav_v03 as v3
from training_public.rescue_marker_v163 import board_geometry,camera_axes,fmt
from training_public.rescue_marker_contract import FOV, TARGET_ID, dictionary
from training_public.rescue_task_v182 import ANGLES, make_model
from training_public.rescue_marker_motion_report_v168 import OPTICAL_MOUNT

STRATA=("shifted_panel","yawed_board","long_range","dual_panel","clear_ood","absent_ood")
OOD_DEV=tuple(range(19200,19212))
OOD_HOLDOUT=tuple(range(19800,19812))
NOMINAL_HOLDOUT=tuple(range(19880,19884))
SCOPE={"ood_test":OOD_DEV,"ood_holdout":OOD_HOLDOUT,"nominal_holdout":NOMINAL_HOLDOUT}


def case(seed,group):
    """Deterministically bind new seeds to explicit factors; no policy access."""
    if group not in SCOPE or seed not in SCOPE[group]:
        raise ValueError((seed,group))
    k=SCOPE[group].index(seed);rng=np.random.default_rng(seed+9913)
    if group=="nominal_holdout":
        return dict(group=group,seed=seed,stratum="nominal",domain="nominal" if (seed//4)%2==0 else "extreme",
            drift_xy_m_s=[0.,0.],drift_yaw_rad_s=0.,synthetic_odom_drift=False)
    # Two rows per factor, side and drift balanced by within-factor index; coupled
    # nuisance factors are *not* an isolated causal study of drift.
    family=STRATA[k//2];side=1 if k%2==0 else -1;drift=k%2==1
    yaw_sign=1 if rng.random()<.5 else -1
    angle=float(rng.uniform(-.22,.22));center=np.array([rng.uniform(2.22,2.52),side*rng.uniform(.08,.30),rng.uniform(.39,.49)])
    panels=[]
    def panel(dx,dy,hx,hy,angle):
        panels.append(dict(x=float(center[0]-dx),y=float(center[1]+dy),z=.45,hx=hx,hy=hy,hz=.22,yaw=angle))
    if family=="shifted_panel":
        center[1]=side*rng.uniform(.22,.42);panel(rng.uniform(.30,.48),-side*rng.uniform(.05,.15),.035,float(rng.uniform(.15,.25)),float(rng.uniform(-.25,.25)))
    elif family=="yawed_board":
        angle=float(side*(1 if k%2==0 else -1)*rng.uniform(.52,.82))
        panel(rng.uniform(.32,.43),-side*rng.uniform(.01,.08),.035,float(rng.uniform(.15,.22)),float(rng.uniform(-.2,.2)))
    elif family=="long_range":
        center[0]=rng.uniform(2.78,3.03);panel(rng.uniform(.33,.53),-side*rng.uniform(.02,.10),.035,float(rng.uniform(.16,.23)),float(rng.uniform(-.15,.15)))
    elif family=="dual_panel":
        panel(.37,-side*.045,.035,.18,float(rng.uniform(-.12,.12)))
        # Additional narrow, offset partial visual blocker; independently randomized.
        panel(float(rng.uniform(.14,.25)),side*float(rng.uniform(.11,.18)),.024,float(rng.uniform(.06,.10)),float(rng.uniform(-.22,.22)))
    elif family=="clear_ood":
        center[0]=rng.uniform(2.52,2.76);center[1]=side*rng.uniform(.28,.51);angle=float(rng.uniform(-.36,.36))
    elif family=="absent_ood":
        center[0]=rng.uniform(2.20,2.75);center[1]=side*rng.uniform(.16,.42);angle=float(rng.uniform(-.36,.36))
        if k%2:panel(.37,-side*.05,.035,.18,0.)
    drift_xy=np.array([float(rng.choice([-1,1]))*.0014,float(rng.choice([-1,1]))*.0011]) if drift else np.zeros(2)
    return dict(group=group,seed=seed,stratum=family,side=side,center=center.tolist(),board_yaw=angle,panels=panels,
        target_present=family!="absent_ood",negative_style="one_bit" if k%2 else "other_id",
        domain="nominal" if k%2==0 else "extreme",
        synthetic_odom_drift=drift,drift_xy_m_s=drift_xy.tolist(),drift_yaw_rad_s=float(yaw_sign*.0018 if drift else 0.))


def observed_pose(spec,tick,xy,yaw):
    """Synthetic bias on an already estimated pose, not true pose.

    Shared by both comparator arms, same deterministic signal at each tick.
    """
    seconds=.1*tick
    return np.asarray(xy,float)+seconds*np.asarray(spec["drift_xy_m_s"],float),float(old.wrap(yaw+seconds*spec["drift_yaw_rad_s"]))


def ood_model(cache,seed,mode,group):
    spec=case(seed,group)
    if group=="nominal_holdout":
        model,points,boxes,meta=make_model(cache,seed,"v198_nominal_"+mode)
        return model,points,boxes,meta,spec
    side=spec["side"];center=np.asarray(spec["center"],float);angle=spec["board_yaw"]
    points=np.asarray([[1.10,0.],[.95,side*1.15],[1.65,side*1.12]],float)
    # Same physical world and low-level navigation contract as v183.
    boxes=np.asarray([[3.55,-side*1.60,.22,.22,.27]],float)
    code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID if spec["target_present"] else 23,6)
    if not spec["target_present"] and spec["negative_style"]=="one_bit":
        code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6).copy()
        i,j=1+(seed//7)%4,1+(seed//11)%4;code[i,j]=255-code[i,j]
    world=[];face,names=board_geometry(world,"beacon",center,angle,code)
    world=[w.replace('<geom ','<geom group="4" ',1) for w in world]
    for i,p in enumerate(spec["panels"]):
        # Visual-only panels and board are excluded from range/physical collision.
        ang=p["yaw"];xyaxes=fmt([math.cos(ang),math.sin(ang),0.,-math.sin(ang),math.cos(ang),0.])
        world.append(f'<geom name="beacon_occluder_{i}" group="5" type="box" pos="{p["x"]} {p["y"]} {p["z"]}" size="{p["hx"]} {p["hy"]} {p["hz"]}" xyaxes="{xyaxes}" rgba=".27 .30 .33 1" contype="0" conaffinity="0"/>')
    name=f"mission_v198_{group}_{seed}_{mode}";tree=ET.parse(cache/"go2/go2.xml");base=tree.find(".//body[@name='base']")
    for i,a in enumerate(ANGLES):
        _,right,up=camera_axes(a)
        ET.SubElement(base,"camera",name=f"mission_cam_{i}",pos=fmt(OPTICAL_MOUNT),xyaxes=fmt(np.r_[right,up]),fovy=str(FOV))
    cam_file=f"go2_{name}_camera.xml";tree.write(cache/"go2"/cam_file,encoding="unicode")
    v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],points[-1])
    path=cache/"go2"/f"nav_v03_{name}.xml"
    xml=path.read_text().replace('file="go2.xml"',f'file="{cam_file}"')
    xml=xml.replace("</asset>",'<material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset>')
    path.write_text(xml.replace("</worldbody>","".join(world)+"</worldbody>"))
    m=mj.MjModel.from_xml_path(str(path))
    visual=[i for i in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("beacon_")]
    assert visual and all(m.geom_group[i] in (4,5) and m.geom_contype[i]==m.geom_conaffinity[i]==0 for i in visual)
    meta=dict(kind=spec["stratum"],target_present=spec["target_present"],true_face_world=face.tolist() if spec["target_present"] else None,
         board_face_world=face.tolist(),target_geoms=names,board_center=center.tolist(),board_yaw=angle,side=side,panels=spec["panels"])
    return m,points,boxes,meta,spec
