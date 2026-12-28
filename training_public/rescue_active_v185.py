# SPDX-License-Identifier: Apache-2.0
"""Bounded visibility-preserving active verification from accepted RGB evidence.

Causal runtime inputs: accepted marker pose estimate, camera extrinsics, estimated
odometry, measured LiDAR, observed map, clock, and motion status. No simulated
marker/panel geometry, masks, true pose or fixture class. The first three survey
stations and original frozen report gate are unchanged. One optional extra view
is permitted only after an already-accepted current-station scan.
"""
import math

import numpy as np
from training_public import nav_v01 as old, nav_motion_v67 as v67, nav_stall_v73 as v73, nav_clearance_v70 as v70
from training_public.nav_frontier_diagnose_v175 import map_block
from training_public.rescue_marker_contract import FOV, W, H
from training_public.rescue_task_v182 import Mission, CONF, ANGLES, verified_pair

# Frozen before the independently evaluated v186 cohort; no per-fixture values.
# Position uncertainty is a design margin, NOT a calibrated confidence region.
ACTIVE = dict(max_observations=18, min_remaining_images=3, min_remaining_s=26.,
    step_m=(.68,.62), direction_offsets_deg=(0.,-12.,12.,-24.,24.),
    min_standoff_m=.55, max_standoff_m=2.8, max_uncertainty_m=.20,
    base_uncertainty_m=.06, motion_separation_margin_m=.045,
    fov_margin_deg=9., alignment_ticks=60, align_speed_rad_s=.65,
    settle_ticks=3, maximum_extra_scans=3, max_extra_scan_ticks=26)
HFOV = math.atan((W / H) * math.tan(math.radians(FOV) / 2))
VIEW_LIMIT = HFOV - math.radians(ACTIVE["fov_margin_deg"])


def view_choice(xy, yaw, target):
    delta = np.asarray(target, float) - xy
    bearing = math.atan2(delta[1], delta[0])
    angles = [float(old.wrap(bearing - yaw - a)) for a in ANGLES]
    j = min(range(len(angles)), key=lambda i: abs(angles[i]))
    return int(j), float(angles[j]), bool(abs(angles[j]) <= VIEW_LIMIT)


def target_hypothesis(reports, station):
    """Accepted reports only. Use robust center and an explicit uncertainty margin."""
    same = [r for r in reports if r["station"] == station]
    if not same:
        return None
    values = np.asarray([r["estimated_world_xy_m"] for r in same], float)
    center = np.median(values, axis=0)
    spread = float(np.max(np.linalg.norm(values - center, axis=1)))
    # Pixel residual / observed minimum side scales a geometric position margin.
    # Includes nominal odometry allowance; does not establish statistical coverage.
    scale = max(float(r["range_m"] * max(.5, r["reprojection_rms_px"]) / r["min_side_px"]) for r in same)
    uncertainty = ACTIVE["base_uncertainty_m"] + spread + scale
    if not np.isfinite(uncertainty) or uncertainty > ACTIVE["max_uncertainty_m"]:
        return None
    latest = same[-1]
    return dict(center=center.tolist(),uncertainty_m=float(uncertainty),
        spread_m=spread,scale_margin_m=scale,n=len(same),
        source_tick=latest["tick"],source_image_sha=latest["image_sha"],
        source_xy=latest["estimated_xy"],
        estimated_range_m=float(latest["range_m"]),min_side_px=float(latest["min_side_px"]))


def candidates(evidence, blocked, scan, xy, yaw, belief):
    # The observed ray has already supported a valid report. Prefer a shorter
    # range along (or near) that same ray to preserve visibility. Previous v182
    # lateral/away-first rule was not tied to the observed ray and failed.
    target = np.asarray(belief["center"],float); delta = target-xy
    distance = float(np.linalg.norm(delta)); sigma=belief["uncertainty_m"]
    if not np.isfinite(distance) or distance <= 1e-6:
        return None,[]
    c0=old.cell(xy)
    if not (0<=c0[0]<blocked.shape[0] and 0<=c0[1]<blocked.shape[1]) or blocked[c0]:
        return None,[]
    bearing=math.atan2(delta[1],delta[0]); records=[]
    for step in ACTIVE["step_m"]:
        for offset_deg in ACTIVE["direction_offsets_deg"]:
            theta=bearing+math.radians(offset_deg)
            direction=np.array([math.cos(theta),math.sin(theta)])
            goal=np.asarray(xy)+step*direction
            travel_turn=abs(float(old.wrap(theta-yaw)))
            standoff=float(np.linalg.norm(target-goal))
            sep=float(np.linalg.norm(goal-np.asarray(belief["source_xy"])))
            sep_margin=sep-CONF["arrival_m"]-CONF["verify_min_viewpoint_m"]
            sufficient_sep=sep_margin>=ACTIVE["motion_separation_margin_m"]
            in_range=standoff-sigma>=ACTIVE["min_standoff_m"] and standoff+sigma<=ACTIVE["max_standoff_m"]
            cells=[old.cell(p) for p in np.linspace(xy,goal,15)[1:]]
            known=all(0<=c[0]<blocked.shape[0] and 0<=c[1]<blocked.shape[1] and evidence[c]<0 for c in cells)
            grid=bool(v67.segment_clear(blocked,xy,goal))
            live=v70.live_distance(scan,yaw,direction,step)
            turn=travel_turn<=v67.CONF["heading_rad"] or v73.turn_clear(blocked,scan,xy,yaw)
            cam,residual,camera_center=view_choice(goal,theta,target)
            # Bearing uncertainty induced by localization margin at planned standoff.
            bearing_sigma=math.asin(min(1.,sigma/max(standoff,1e-6)))
            centered=abs(residual)+bearing_sigma<=VIEW_LIMIT
            # Approximate pixel-side gain; this is an orientation/range score,
            # not a prediction of actual visible pixels or a guarantee of decoding.
            pixel_gain=distance/max(standoff,1e-6)
            score=2.0*pixel_gain-2.5*abs(math.radians(offset_deg))-.35*travel_turn-.7*abs(residual)-bearing_sigma
            eligible=bool(sufficient_sep and in_range and known and grid and live is not None and
                live>=v67.CONF["minimum_clearance_m"] and turn and centered and camera_center)
            records.append(dict(goal=goal.tolist(),step_m=step,offset_deg=offset_deg,standoff_m=standoff,
                standoff_lower_m=standoff-sigma,separation_margin_m=sep_margin,known_free=bool(known),
                grid=grid,live_m=live,turn_clear=bool(turn),travel_turn_rad=travel_turn,
                arrival_camera=cam,arrival_camera_residual_rad=residual,bearing_margin_rad=bearing_sigma,
                pixel_gain_estimate=pixel_gain,score=float(score),eligible=eligible))
    eligible=[r for r in records if r["eligible"]]
    best=max(eligible,key=lambda r:r["score"]) if eligible else None
    return np.asarray(best["goal"]) if best is not None else None, records


class VisibilityMission(Mission):
    def __init__(self,points):
        super().__init__(points,True)
        self.extra_attempted=False;self.extra_station=None;self.capture_count=0
        self.attempts=[];self.hypothesis=None;self.align_settle=0;self.extra_scan_count=0

    def control(self,tick,scan,xy,yaw,vel,observe):
        def limited(view):
            if self.capture_count>=ACTIVE["max_observations"]:return None
            self.capture_count+=1
            return observe(view)
        can_capture=limited if observe is not None and self.capture_count<ACTIVE["max_observations"] else None
        if self.state=="NAVIGATE" and self.station==self.extra_station and np.linalg.norm(xy-self.active_goal)<CONF["arrival_m"]:
            super().control(tick,scan,xy,yaw,vel,None)
            self.align_settle=0
            self.goto(tick,"ALIGN_ACTIVE")
            return np.zeros(3)
        if self.state=="ALIGN_ACTIVE":
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
            j,theta,inside=view_choice(xy,yaw,self.hypothesis["center"])
            # Use closest available virtual camera; unlike v182B we do not
            # insist on front-facing alignment or rotate through unnecessary yaw.
            if inside:
                self.align_settle+=1
                if self.align_settle>=ACTIVE["settle_ticks"]:
                    self.event(tick,"active_camera_aligned",view=j,residual_rad=theta)
                    self.goto(tick,"SCAN_ACTIVE")
                return np.zeros(3)
            self.align_settle=0
            if tick-self.enter>=ACTIVE["alignment_ticks"] or not v73.turn_clear(b,scan,xy,yaw):
                self.event(tick,"active_alignment_abstain",view=j,residual_rad=theta)
                self.goto(tick,"RETURN",np.zeros(2));return np.zeros(3)
            self.event(tick,"active_turn",view=j,residual_rad=theta)
            return np.array([0.,0.,math.copysign(ACTIVE["align_speed_rad_s"],theta)])
        if self.state=="SCAN_ACTIVE":
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            if can_capture is not None and tick>self.enter and self.last_scan_tick!=tick:
                j,theta,inside=view_choice(xy,yaw,self.hypothesis["center"])
                if inside:
                    self.last_scan_tick=tick;self.extra_scan_count+=1
                    report=can_capture(j)
                    self.event(tick,"active_capture",view=j,residual_rad=theta,accepted=bool(report))
                    if report:
                        r=dict(report,station=self.station);self.reports.append(r)
                        self.event(tick,"detection",station=self.station,view=j,image_sha=r["image_sha"])
                        pair=next((a for a in self.reports[:-1] if verified_pair(a,r)),None)
                        if pair is not None:
                            self.confirmed=dict(tick=int(tick),position_xy_m=((np.asarray(pair["estimated_world_xy_m"])+r["estimated_world_xy_m"])/2).tolist(),evidence=[pair,r])
                            self.event(tick,"verified_report",station=self.station,report=self.confirmed)
                            self.goto(tick,"RETURN",np.zeros(2));return np.zeros(3)
            if self.extra_scan_count>=ACTIVE["maximum_extra_scans"] or tick-self.enter>=ACTIVE["max_extra_scan_ticks"]:
                self.event(tick,"active_scan_exhausted",scans=self.extra_scan_count)
                self.goto(tick,"RETURN",np.zeros(2))
            return np.zeros(3)
        cmd=super().control(tick,scan,xy,yaw,vel,can_capture)
        # Preserve all original planned opportunities and require at least one
        # current-station accepted detection, plus full current cyclic scan.
        if (cmd is not None and self.state=="SCAN" and not self.todo and self.confirmed is None
            and not self.extra_attempted and self.view_idx>=3 and
            ACTIVE["max_observations"]-self.capture_count>=ACTIVE["min_remaining_images"]
            and CONF["total_s"]-.1*tick>=ACTIVE["min_remaining_s"]):
            belief=target_hypothesis(self.reports,self.station)
            if belief is not None:
                self.extra_attempted=True
                b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
                goal,choices=candidates(self.tracker.evidence,b,scan,xy,yaw,belief)
                record=dict(tick=tick,estimated_xy=xy.tolist(),estimated_yaw=float(yaw),capture_count=self.capture_count,
                            source_station=self.station,hypothesis=belief,choices=choices,selected=None if goal is None else goal.tolist(),
                            scan=scan.tolist(),map_shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),
                            evidence=self.tracker.evidence.tolist())
                self.attempts.append(record)
                self.event(tick,"active_ray_decision",selected=record["selected"],source_image_sha=belief["source_image_sha"])
                if goal is not None:
                    self.station=len(self.points);self.extra_station=self.station
                    self.points=np.vstack([self.points,goal]);self.hypothesis=belief
                    self.view_idx=0;self.goto(tick,"NAVIGATE",goal)
                    return np.zeros(3)
        return cmd
