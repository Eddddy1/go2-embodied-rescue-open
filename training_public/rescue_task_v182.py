# SPDX-License-Identifier: Apache-2.0
"""XR-Harness-inspired mission skills, evidence checking and native fixture.
No XR/Harness service or external model; no true geometry in mission runtime.
"""
import math,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import cv2
import mujoco as mj
from training_public import nav_v01 as old,nav_v03 as v3,nav_stall_v73 as v73,nav_clearance_v70 as v70
from training_public.nav_censor_v82 import CensorTracker
from training_public.nav_frontier_diagnose_v175 import map_block
from training_public.rescue_marker_v163 import board_geometry,camera_axes,fmt
from training_public.rescue_marker_contract import W,H,FOV,SIDE,TARGET_ID,dictionary,sha
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_report_v165 import relative_report
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_pan_report_v171 import estimate_pan_xy
from training_public.rescue_marker_motion_report_v168 import OPTICAL_MOUNT

# Frozen across arms; task-level budget is separate from v180 38 s single goal.
GATE_PATH=Path(__file__).resolve().parents[1]/"evidence/rescue_marker_qualify_v174/locked_candidate.json"
GATE_SHA="b79f9a7ffbec23272c5c920d0f30df4f6017307239821bef88a3a495987e1b56"
def locked_gate():
    raw=GATE_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=GATE_SHA:raise ValueError("v174 marker gate differs")
    return json.loads(raw)["gate"]
GATE=locked_gate()
ANGLES=(0.,math.radians(65),math.radians(-65))
CONF=dict(total_s=65.,leg_ticks=120,scan_ticks=30,return_ticks=180,settle_ticks=12,
          arrival_m=.30,physical_arrival_m=.35,blocked_streak=8,verify_min_viewpoint_m=.25,
          verify_max_xy_delta_m=.20,report_max_error_m=.20,stop_m_s=.10)
KINDS=("clear","blocked","occluded","absent")
# A mission manifest defines survey stations independently of marker placement.
def fixture(seed):
    rng=np.random.default_rng(seed);kind=KINDS[seed%4];side=1 if (seed//4)%2==0 else -1
    points=np.array([[1.10,0.],[.95,side*1.15],[1.65,side*1.12]],float)
    # Shared background obstacle, away from mission route. Prevent world-perfect empty scans.
    boxes=[[3.55,-side*1.60,.22,.22,.27]]
    if kind=="blocked":boxes.append([1.10+rng.uniform(-.03,.03),rng.uniform(-.03,.03),.15,.25,.30])
    center=np.array([2.35+rng.uniform(-.10,.10),side*rng.uniform(.06,.22),rng.uniform(.40,.47)])
    angle=float(rng.uniform(-.15,.15));present=kind!="absent"
    code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID if present else 23,6)
    if not present and (seed//4)%2:
        code=cv2.aruco.generateImageMarker(dictionary(),TARGET_ID,6).copy();i,j=1+(seed//7)%4,1+(seed//11)%4;code[i,j]=255-code[i,j]
    world=[];face,names=board_geometry(world,"beacon",center,angle,code)
    world=[w.replace('<geom ','<geom group="4" ',1) for w in world]
    if kind=="occluded":
        # Noncollision visual panel. Does not provide map truth; side view can reveal the target.
        x=center[0]-.37;y=center[1]-.04*side
        world.append(f'<geom name="beacon_occluder" group="5" type="box" pos="{x} {y} .45" size=".035 .19 .22" rgba=".27 .30 .33 1" contype="0" conaffinity="0"/>')
    return np.asarray(boxes,float),points,world,dict(kind=kind,target_present=present,true_face_world=face.tolist() if present else None,
         board_face_world=face.tolist(),target_geoms=names,board_center=center.tolist(),board_yaw=angle,side=side)

def make_model(cache,seed,mode):
    boxes,points,world,meta=fixture(seed);name=f"mission_v183_{seed}_{mode}"
    source=cache/"go2/go2.xml";tree=ET.parse(source);base=tree.find(".//body[@name='base']")
    for j,angle in enumerate(ANGLES):
        _,right,up=camera_axes(angle)
        ET.SubElement(base,"camera",name=f"mission_cam_{j}",pos=fmt(OPTICAL_MOUNT),xyaxes=fmt(np.r_[right,up]),fovy=str(FOV))
    cam_file=f"go2_{name}_camera.xml";tree.write(cache/"go2"/cam_file,encoding="unicode")
    # Exactly the old physical model and obstacle generator, separate noncolliding observation geometry.
    v3.model_scene(cache,name,np.c_[boxes,np.zeros(len(boxes))],points[-1])
    path=cache/"go2"/f"nav_v03_{name}.xml";s=path.read_text().replace('file="go2.xml"',f'file="{cam_file}"')
    s=s.replace("</asset>",'<material name="paper" rgba=".96 .96 .96 1" specular="0" shininess="0"/><material name="ink" rgba=".008 .008 .008 1" specular="0" shininess="0"/></asset>')
    s=s.replace("</worldbody>","".join(world)+"</worldbody>");path.write_text(s)
    m=mj.MjModel.from_xml_path(str(path))
    visual=[i for i in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("beacon_")]
    assert visual and all(m.geom_group[i] in (4,5) and m.geom_contype[i]==m.geom_conaffinity[i]==0 for i in visual)
    return m,points,boxes,meta

def estimate_world(report,xy,yaw,view):
    return estimate_pan_xy(report["camera_cv_xyz_m"],xy,yaw,ANGLES[view]).tolist()

class OpticalObserver:
    """Returns only RGB-derived report + estimated transforms; truth stored separately."""
    def __init__(self,m,meta):
        self.m=m;self.meta=meta;self.renderer=mj.Renderer(m,H,W);self.detector=Detector()
        self.opt=mj.MjvOption();self.opt.geomgroup[:]=1;self.opt.geomgroup[3]=0;self.opt.sitegroup[:]=0
        self.rows=[];self.images=[];self.masks=[]
        self.ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,k) for k in meta["target_geoms"]])
    def __call__(self,tick,d,xy,yaw,view):
        before=sha(np.r_[d.qpos,d.qvel,d.ctrl]);camera=f"mission_cam_{view}"
        self.renderer.disable_segmentation_rendering();self.renderer.update_scene(d,camera=camera,scene_option=self.opt);rgb=self.renderer.render().copy()
        det=self.detector.detect(rgb,"full");report=relative_report(det,GATE) if gate_accept(det,GATE) else None
        if report:
            report=dict(report,estimated_world_xy_m=estimate_world(report,xy,yaw,view),tick=int(tick),view=int(view),
                        estimated_xy=xy.tolist(),estimated_yaw=float(yaw),image_sha=sha(rgb))
        self.renderer.enable_segmentation_rendering();self.renderer.update_scene(d,camera=camera,scene_option=self.opt);seg=self.renderer.render().copy()
        mask=np.isin(seg[...,0],self.ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
        assert sha(np.r_[d.qpos,d.qvel,d.ctrl])==before
        truth=self.meta["true_face_world"];err=None if report is None or truth is None else float(np.linalg.norm(np.asarray(report["estimated_world_xy_m"])-np.asarray(truth)[:2]))
        self.rows.append(dict(tick=int(tick),view=int(view),rgb_sha=sha(rgb),mask_sha=sha(mask),board_pixels=int(mask.sum()),report=report,error_m=err,detected_ids=det["detected_ids"]))
        self.images.append(rgb);self.masks.append(mask)
        return report
    def close(self):self.renderer.close()

def verified_pair(a,b):
    # Same marker ID, separate station and physical estimated viewpoint, distinct actual RGB receipts.
    if a["station"]==b["station"] or a["image_sha"]==b["image_sha"] or a["tick"]>=b["tick"]:return False
    if a["instrumented_marker_id"]!=b["instrumented_marker_id"]:return False
    if np.linalg.norm(np.asarray(a["estimated_xy"])-b["estimated_xy"])<CONF["verify_min_viewpoint_m"]:return False
    return bool(np.linalg.norm(np.asarray(a["estimated_world_xy_m"])-b["estimated_world_xy_m"])<=CONF["verify_max_xy_delta_m"])

class Mission:
    """Deterministic Brain/Watcher-style FSM above the same frozen CensorTracker.
    Receives mission waypoint manifest, sensor observations and skill status only.
    """
    def __init__(self,points,adaptive):
        self.points=np.asarray(points,float);self.adaptive=bool(adaptive);self.tracker=CensorTracker("censor")
        self.todo=list(range(len(points)));self.station=self.todo.pop(0);self.state="NAVIGATE"
        self.enter=0;self.blocked=0;self.events=[];self.reports=[];self.confirmed=None;self.view_idx=0;self.arrivals=[]
        self.returned=False;self.done=False;self.goal_switches=0;self.active_goal=self.points[self.station].copy()
        self.last_scan_tick=-1;self.last_path_clear=None
    def event(self,tick,kind,**kw):self.events.append(dict(tick=int(tick),kind=kind,**kw))
    def switch_goal(self,g):
        # Keep fused observed occupancy and clock; reset only task-specific path/recovery.
        self.active_goal=np.asarray(g,float).copy();q=self.tracker;q.path=[];q.target=None;q.anchor=None;q.streak=0;q.cooldown=0;q.align_ticks=0;q.recovery_target=False
        self.goal_switches+=1
    def goto(self,tick,state,goal=None):
        self.state=state;self.enter=tick;self.blocked=0
        if goal is not None:self.switch_goal(goal)
        self.event(tick,"transition",state=state,station=self.station,goal=self.active_goal.tolist())
    def next_station(self,tick):
        if not self.todo:
            self.event(tick,"survey_exhausted",station=self.station,confirmed=self.confirmed is not None)
            self.goto(tick,"RETURN",np.zeros(2));return
        # Fixed order is intentionally shared; the adaptive arm changes when a failed station is abandoned, not truth-based scoring.
        self.station=self.todo.pop(0);self.view_idx=0;self.goto(tick,"NAVIGATE",self.points[self.station])
    def control(self,tick,scan,xy,yaw,vel,observe):
        if tick==0:self.event(tick,"transition",state=self.state,station=self.station,goal=self.active_goal.tolist())
        if self.done:return None
        if self.state=="NAVIGATE":
            if np.linalg.norm(xy-self.active_goal)<CONF["arrival_m"]:
                self.arrivals.append(self.station);self.event(tick,"arrived",station=self.station,estimated_xy=xy.tolist(),goal=self.active_goal.tolist())
                self.goto(tick,"SCAN")
            elif tick-self.enter>=CONF["leg_ticks"]:
                self.event(tick,"navigation_timeout",station=self.station);self.next_station(tick)
            else:
                cmd=self.tracker(scan,xy,yaw,self.active_goal,np.zeros(3));b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
                gy,gx=old.cell(self.active_goal);is_blocked=not(0<=gy<b.shape[0] and 0<=gx<b.shape[1]) or bool(b[gy,gx])
                self.blocked=self.blocked+1 if is_blocked and not self.tracker.path else 0
                if self.adaptive and self.blocked>=CONF["blocked_streak"]:
                    self.event(tick,"blocked_recovery",station=self.station,streak=self.blocked,estimated_xy=xy.tolist(),
                               observed_goal_cell=[int(gy),int(gx)],observed_goal_blocked=is_blocked,observed_path_count=len(self.tracker.path))
                    self.next_station(tick);return np.zeros(3)
                return cmd
        if self.state=="SCAN":
            # Maintain observed map during the stationary scan; same tracker, no physical reset.
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            if observe is not None and tick>self.enter and self.last_scan_tick!=tick:
                view=self.view_idx%3;self.view_idx+=1;self.last_scan_tick=tick
                report=observe(view)
                if report:
                    r=dict(report,station=self.station);self.reports.append(r);self.event(tick,"detection",station=self.station,view=view,image_sha=r["image_sha"])
                    pair=next((a for a in self.reports[:-1] if verified_pair(a,r)),None)
                    if pair is not None:
                        self.confirmed=dict(tick=int(tick),position_xy_m=((np.asarray(pair["estimated_world_xy_m"])+r["estimated_world_xy_m"])/2).tolist(),
                                          evidence=[pair,r]);self.event(tick,"verified_report",station=self.station,report=self.confirmed)
                        self.goto(tick,"RETURN",np.zeros(2));return np.zeros(3)
            if tick-self.enter>=CONF["scan_ticks"]:
                self.event(tick,"scan_finished",station=self.station);self.next_station(tick)
            return np.zeros(3)
        if self.state=="RETURN":
            if np.linalg.norm(xy-self.active_goal)<CONF["arrival_m"]:
                self.event(tick,"return_arrived",estimated_xy=xy.tolist(),goal=self.active_goal.tolist());self.goto(tick,"SETTLE")
            elif tick-self.enter>=CONF["return_ticks"]:
                self.event(tick,"return_timeout");self.done=True;return None
            else:return self.tracker(scan,xy,yaw,self.active_goal,np.zeros(3))
        if self.state=="SETTLE":
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            if tick-self.enter>=CONF["settle_ticks"] and np.linalg.norm(vel[3:5])<=CONF["stop_m_s"]:
                self.returned=True;self.done=True;self.event(tick,"settled",estimated_xy=xy.tolist());return None
            return np.zeros(3)
        # A navigation timeout may have switched to a fresh destination.
        return np.zeros(3)
