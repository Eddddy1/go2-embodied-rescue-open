# SPDX-License-Identifier: Apache-2.0
"""Corrected active verify: finish the current scan cycle, then align safely.
Revises a failed development candidate without loosening image or physics gates.
"""
import math
import numpy as np
from training_public import nav_v01 as old,nav_motion_v67 as v67,nav_stall_v73 as v73,nav_clearance_v70 as v70
from training_public.nav_frontier_diagnose_v175 import map_block
from training_public.rescue_task_v182 import Mission,CONF
from training_public.rescue_active_verify_v183 import ACTIVE_CONF,candidate_point
ALIGN_CONF=dict(required_current_station_cycle=3,align_ticks=80,heading_rad=.30,yaw_speed_rad_s=.8)

class RevisedMission(Mission):
    def __init__(self,points,adaptive=True):
        super().__init__(points,adaptive);self.extra_attempted=False;self.capture_count=0;self.attempts=[]
        self.verify_xy=None;self.extra_station=None
    def control(self,tick,scan,xy,yaw,vel,observe):
        def limited(view):
            if self.capture_count>=ACTIVE_CONF["max_observations"]:return None
            self.capture_count+=1;return observe(view)
        # Record arrival using inherited watcher before aligning virtual camera heading.
        if self.state=="NAVIGATE" and self.station==self.extra_station and np.linalg.norm(xy-self.active_goal)<CONF["arrival_m"]:
            super().control(tick,scan,xy,yaw,vel,None);self.goto(tick,"ALIGN_VERIFY")
            return np.zeros(3)
        if self.state=="ALIGN_VERIFY":
            self.tracker(scan,xy,yaw,xy,np.zeros(3))
            b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
            d=self.verify_xy-xy;theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
            if abs(theta)<=ALIGN_CONF["heading_rad"]:
                self.event(tick,"verify_aligned",theta=theta);self.view_idx=0;self.goto(tick,"SCAN");return np.zeros(3)
            if tick-self.enter>=ALIGN_CONF["align_ticks"]:
                self.event(tick,"verify_align_timeout",theta=theta);self.view_idx=0;self.goto(tick,"SCAN");return np.zeros(3)
            if not v73.turn_clear(b,scan,xy,yaw):
                # Fail closed; no added movement on exhausted or unmeasured clearance.
                self.event(tick,"verify_turn_veto",theta=theta);self.view_idx=0;self.goto(tick,"SCAN");return np.zeros(3)
            nearest=v70.live_distance(scan,yaw,np.array([1.,0.]),0.)
            cmd=np.array([0.,0.,math.copysign(ALIGN_CONF["yaw_speed_rad_s"],theta)])
            self.event(tick,"verify_turn",theta=theta,nearest_m=nearest,cmd=cmd.tolist())
            return cmd
        cmd=super().control(tick,scan,xy,yaw,vel,limited if observe is not None and self.capture_count<ACTIVE_CONF["max_observations"] else None)
        # Never leave before one full current station pan cycle, and use CURRENT station evidence.
        # Prior-station evidence alone caused all v182A positive conclusions to fail.
        if (cmd is not None and self.state=="SCAN" and not self.todo and self.confirmed is None and self.reports and not self.extra_attempted
            and self.reports[-1]["station"]==self.station and self.view_idx>=ALIGN_CONF["required_current_station_cycle"]
            and ACTIVE_CONF["max_observations"]-self.capture_count>=ACTIVE_CONF["minimum_remaining_observations"]
            and CONF["total_s"]-.1*tick>=ACTIVE_CONF["minimum_remaining_s"]):
            b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets);r=self.reports[-1]
            goal,choices=candidate_point(self.tracker.evidence,b,scan,xy,yaw,r["estimated_world_xy_m"])
            rec=dict(tick=tick,source_image_sha=r["image_sha"],source_tick=r["tick"],source_station=r["station"],station=self.station,
                     current_cycle_views=self.view_idx,capture_count=self.capture_count,estimated_xy=xy.tolist(),estimated_yaw=yaw,
                     report_xy=r["estimated_world_xy_m"],scan=scan.tolist(),shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),
                     evidence=self.tracker.evidence.tolist(),choices=choices,selected=None if goal is None else goal.tolist())
            self.attempts.append(rec);self.extra_attempted=True
            self.event(tick,"active_verify_decision",selected=rec["selected"],source_image_sha=r["image_sha"],capture_count=self.capture_count)
            if goal is not None:
                self.station=len(self.points);self.extra_station=self.station;self.verify_xy=np.asarray(r["estimated_world_xy_m"])
                self.points=np.vstack([self.points,goal]);self.view_idx=0;self.goto(tick,"NAVIGATE",goal);return np.zeros(3)
        return cmd
