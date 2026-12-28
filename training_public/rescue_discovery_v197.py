# SPDX-License-Identifier: Apache-2.0
"""Bounded observed-only initial coverage and failed-verification recovery."""
import math
import numpy as np
from training_public import nav_v01 as old,nav_motion_v67 as v67,nav_stall_v73 as v73,nav_clearance_v70 as v70
from training_public.nav_frontier_diagnose_v175 import map_block
from training_public.rescue_task_v182 import CONF,verified_pair
from training_public.rescue_active_v185 import ACTIVE,target_hypothesis
from training_public.rescue_active_v191 import CandidateMission as BudgetMission

DISCOVERY=dict(sweep_deg=90.,sweep_ticks=65,sweep_heading_rad=.20,sweep_min_remaining_s=40.,
    search_images=5,search_s=33.,search_scan_limit=2,recovery_images=3,recovery_s=26.,
    max_extra=2,step_m=(.68,.78),angles=(0.,-35.,35.,-65.,65.,-90.,90.,-120.,120.,180.),
    weak_min_side_px=6.,weak_max_rms_px=3.,weak_min_border_px=1.,weak_max_uncertainty_m=.45,
    weak_max_range_m=3.5,min_standoff_m=.60,max_standoff_m=2.8,max_origin_m=2.65)

def select_goal(evidence,b,scan,xy,yaw,history,belief=None,normal=None,verify=False):
    """Rank only known-free measured candidates; optional RGB-derived belief."""
    xy=np.asarray(xy,float);target=np.asarray(belief["center"]) if belief else None
    sigma=belief["uncertainty_m"] if belief else 0.
    seen=np.asarray(history,float).reshape(-1,2) if len(history) else xy[None,:]
    c0=old.cell(xy);choices=[]
    if not(0<=c0[0]<b.shape[0] and 0<=c0[1]<b.shape[1]) or b[c0]:return None,choices
    for step in DISCOVERY["step_m"]:
      for offset in DISCOVERY["angles"]:
        theta=yaw+math.radians(offset);d=np.array([math.cos(theta),math.sin(theta)])
        goal=xy+step*d;turnmag=abs(float(old.wrap(theta-yaw)))
        cells=[old.cell(p) for p in np.linspace(xy,goal,16)[1:]]
        known=all(0<=c[0]<b.shape[0] and 0<=c[1]<b.shape[1] and evidence[c]<0 for c in cells)
        grid=bool(v67.segment_clear(b,xy,goal));live=v70.live_distance(scan,yaw,d,step)
        turn=turnmag<=v67.CONF["heading_rad"] or v73.turn_clear(b,scan,xy,yaw)
        origin=float(np.linalg.norm(goal));novel=float(np.min(np.linalg.norm(seen-goal,axis=1)))
        score=1.8*novel-.35*turnmag-.22*origin
        standoff=incidence=ray_new=source_cos=sep=None;target_ok=True
        if target is not None:
            v=goal-target;dist=float(np.linalg.norm(v));standoff=dist
            oldray=xy-target;src=np.asarray(belief["source_xy"]);sr=src-target
            if min(dist,np.linalg.norm(oldray),np.linalg.norm(sr))<1e-8:target_ok=False
            else:
                unit=v/dist;incidence=float(normal@unit) if normal is not None else 0.
                ray_new=float(math.acos(np.clip(unit@(oldray/np.linalg.norm(oldray)),-1.,1.)))
                source_cos=float(unit@(sr/np.linalg.norm(sr)))
                sep=float(np.linalg.norm(goal-src)-CONF["arrival_m"]-CONF["verify_min_viewpoint_m"])
                target_ok=dist-sigma>=DISCOVERY["min_standoff_m"] and dist+sigma<=DISCOVERY["max_standoff_m"]
                if verify:target_ok=target_ok and sep>=ACTIVE["motion_separation_margin_m"]
                score+=1.25*ray_new+.65*source_cos+1.50*incidence+.40/max(dist,.4)
        eligible=known and grid and live is not None and live>=v67.CONF["minimum_clearance_m"] and turn and target_ok and origin<=DISCOVERY["max_origin_m"]
        choices.append(dict(goal=goal.tolist(),step_m=step,offset_deg=offset,known_free=bool(known),grid=grid,live_m=live,turn_clear=bool(turn),
             turn_rad=turnmag,origin_m=origin,novelty_m=novel,standoff_m=standoff,incidence_cos=incidence,ray_novelty_rad=ray_new,
             source_ray_cos=source_cos,separation_margin_m=sep,eligible=bool(eligible),score=float(score)))
    eligible=[r for r in choices if r["eligible"]]
    return (np.asarray(max(eligible,key=lambda r:r["score"])["goal"]) if eligible else None),choices

class DiscoveryMission(BudgetMission):
    def __init__(self,points):
        super().__init__(points)
        self.feedback=[];self.sweep_attempted=False;self.sweep_captured=False;self.sweep_settle=0
        self.discovery_attempted=False;self.recovery_attempted=False;self.discovery_station=None
    def record_feedback(self,record):self.feedback.append(record)
    def _ready(self,tick,images,seconds):
        return (set(range(self.planned_stations)).issubset(self.arrivals) and len(self.points)-self.planned_stations<DISCOVERY["max_extra"]
            and ACTIVE["max_observations"]-self.capture_count>=images and CONF["total_s"]-.1*tick>=seconds)
    def _choose(self,tick,scan,xy,yaw,belief,normal,verify,phase):
        b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
        goal,choices=select_goal(self.tracker.evidence,b,scan,xy,yaw,[f["estimated_xy"] for f in self.feedback],belief,normal,verify)
        rec=dict(tick=tick,phase=phase,estimated_xy=xy.tolist(),estimated_yaw=float(yaw),capture_count=self.capture_count,source_station=self.station,
             hypothesis=belief,normal=None if normal is None else normal.tolist(),history=[f["estimated_xy"] for f in self.feedback],choices=choices,selected=None if goal is None else goal.tolist(),
             scan=scan.tolist(),map_shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),evidence=self.tracker.evidence.tolist())
        self.attempts.append(rec);self.event(tick,phase+"_decision",selected=rec["selected"],nav_only=bool(belief and belief.get("nav_only")))
        return goal
    def _new_goal(self,tick,goal,belief,discovery):
        self.station=len(self.points);self.points=np.vstack([self.points,goal])
        if discovery:self.discovery_station=self.station
        self.extra_station=self.station if belief else None
        self.hypothesis=belief;self.extra_attempted=True;self.view_idx=0;self.extra_scan_count=0;self.align_settle=0
        self.goto(tick,"NAVIGATE",goal)
    def _search(self,tick,scan,xy,yaw):
        if self.discovery_attempted or not self._ready(tick,DISCOVERY["search_images"],DISCOVERY["search_s"]):return False
        self.discovery_attempted=True
        weak=[f for f in self.feedback if f["station"]==self.station and f["weak"]]
        belief=max(weak,key=lambda f:f["weak"]["min_side_px"]/max(.5,f["weak"]["reprojection_rms_px"]))["weak"] if weak else None
        goal=self._choose(tick,scan,xy,yaw,belief,None,False,"discovery")
        if goal is None:return False
        self._new_goal(tick,goal,belief,True);return True
    def _recover(self,tick,scan,xy,yaw):
        if self.recovery_attempted or not self.reports or not self._ready(tick,DISCOVERY["recovery_images"],DISCOVERY["recovery_s"]):return False
        r=self.reports[-1];belief=target_hypothesis(self.reports,r["station"])
        if belief is None:return False
        normal=None;second=r.get("normal_second_rms_px");best=r.get("normal_best_rms_px",0.)
        if "estimated_marker_normal_xy" in r and r.get("normal_horizontal_norm",0.)>=.7 and (second is None or second-best>=1.):
            normal=np.asarray(r["estimated_marker_normal_xy"],float)
        self.recovery_attempted=True
        goal=self._choose(tick,scan,xy,yaw,belief,normal,True,"recovery")
        if goal is None:return False
        self._new_goal(tick,goal,belief,False);return True
    def _accepted(self,tick,view,report):
        if report is None:return False
        r=dict(report,station=self.station);self.reports.append(r)
        self.event(tick,"detection",station=self.station,view=view,image_sha=r["image_sha"])
        pair=next((a for a in self.reports[:-1] if verified_pair(a,r)),None)
        if pair is None:return False
        self.confirmed=dict(tick=int(tick),position_xy_m=((np.asarray(pair["estimated_world_xy_m"])+r["estimated_world_xy_m"])/2).tolist(),evidence=[pair,r])
        self.event(tick,"verified_report",station=self.station,report=self.confirmed);self.goto(tick,"RETURN",np.zeros(2));return True
    def control(self,tick,scan,xy,yaw,vel,observe):
        if self.state=="SWEEP_DISCOVERY":
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
            theta=float(old.wrap(self.sweep_target_yaw-yaw))
            if self.sweep_captured or tick-self.enter>=DISCOVERY["sweep_ticks"] or not v73.turn_clear(b,scan,xy,yaw):
                if tick-self.sweep_origin_enter>=CONF["scan_ticks"]:
                    self.event(tick,"discovery_sweep_finished",captured=self.sweep_captured)
                    self.event(tick,"scan_finished",station=self.station);self.next_station(tick)
                return np.zeros(3)
            if abs(theta)>DISCOVERY["sweep_heading_rad"]:
                self.sweep_settle=0;self.event(tick,"discovery_sweep_turn",residual_rad=theta,estimated_xy=xy.tolist(),estimated_yaw=float(yaw),scan=scan.tolist(),map_shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),turn_clear=True)
                return np.array([0.,0.,math.copysign(ACTIVE["align_speed_rad_s"],theta)])
            self.sweep_settle+=1
            if self.sweep_settle>=ACTIVE["settle_ticks"] and observe is not None and tick>self.enter and self.last_scan_tick!=tick and self.capture_count<ACTIVE["max_observations"]:
                view=1 if self.sweep_sign>0 else 2;self.last_scan_tick=tick;self.capture_count+=1
                report=observe(view);self.event(tick,"discovery_sweep_capture",view=view,accepted=bool(report),capture_count=self.capture_count)
                self.sweep_captured=True;self._accepted(tick,view,report)
            return np.zeros(3)
        before=self.state
        cmd=super().control(tick,scan,xy,yaw,vel,observe)
        if (cmd is not None and self.state=="SCAN" and self.station==self.planned_stations-2 and not self.sweep_attempted
            and not self.reports and self.view_idx>=3 and self.todo and CONF["total_s"]-.1*tick>=DISCOVERY["sweep_min_remaining_s"]
            and ACTIVE["max_observations"]-self.capture_count>=9):
            self.sweep_attempted=True;b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
            if v73.turn_clear(b,scan,xy,yaw):
                delta=self.points[self.todo[0]]-xy;theta=float(old.wrap(math.atan2(delta[1],delta[0])-yaw))
                self.sweep_sign=1. if theta>=0 else -1.
                self.sweep_target_yaw=float(old.wrap(yaw+self.sweep_sign*math.radians(DISCOVERY["sweep_deg"])))
                self.sweep_origin_enter=self.enter;self.sweep_settle=0;self.sweep_captured=False
                self.event(tick,"discovery_sweep_decision",estimated_yaw=yaw,desired_yaw=self.sweep_target_yaw)
                self.goto(tick,"SWEEP_DISCOVERY");return np.zeros(3)
        # Discovery extra: reserve enough frames for a second strictly accepted
        # physical view, rather than spending three repeats at a single point.
        if (cmd is not None and self.station==self.discovery_station and self.state in ("SCAN","SCAN_ACTIVE") and self.confirmed is None):
            own=[r for r in self.reports if r["station"]==self.station]
            if own:
                if self._recover(tick,scan,xy,yaw):return np.zeros(3)
                self.goto(tick,"RETURN",np.zeros(2));return np.zeros(3)
            if max(self.view_idx,self.extra_scan_count)>=DISCOVERY["search_scan_limit"]:
                self.event(tick,"discovery_scan_exhausted",station=self.station);self.goto(tick,"RETURN",np.zeros(2));return np.zeros(3)
        # Retain successful old B; only fallback after incomplete survey or B
        # verification. Positive strict report still comes from parent gate.
        if cmd is not None and self.state=="RETURN" and before in ("SCAN","SCAN_ACTIVE","ALIGN_ACTIVE") and self.confirmed is None:
            if self.reports and self._recover(tick,scan,xy,yaw):return np.zeros(3)
            if not self.reports and self._search(tick,scan,xy,yaw):return np.zeros(3)
        return cmd
