# SPDX-License-Identifier: Apache-2.0
"""Bounded causal active-view verification, tested separately from v182 early recovery."""
import math
import numpy as np
from training_public import nav_v01 as old,nav_motion_v67 as v67,nav_clearance_v70 as v70,nav_stall_v73 as v73
from training_public.nav_frontier_diagnose_v175 import map_block
from training_public.rescue_task_v182 import Mission,CONF

ACTIVE_CONF=dict(max_observations=18,minimum_remaining_observations=3,minimum_remaining_s=23.,
    candidate_step_m=.65,minimum_target_distance_m=.80,maximum_target_distance_m=3.0,
    min_known_free_samples=1.,minimum_capture_station_delta_m=.50,max_extra_waypoints=1)

def candidate_point(evidence,b,scan,xy,yaw,report_xy):
    delta=np.asarray(report_xy,float)-xy;norm=float(np.linalg.norm(delta))
    if norm<1e-6:return None,[]
    unit=delta/norm;perp=np.array([-unit[1],unit[0]])
    results=[]
    c0=old.cell(xy)
    if not(0<=c0[0]<b.shape[0] and 0<=c0[1]<b.shape[1]) or b[c0]:return None,[]
    # Fixed priority: lateral baseline, then farther from target. No true geometry or target pose.
    for label,direction in (("left",perp),("right",-perp),("away",-unit)):
        goal=xy+ACTIVE_CONF["candidate_step_m"]*direction
        # Map and live guard are bounded sampled qualifications, not swept-body certification.
        theta=float(old.wrap(math.atan2(direction[1],direction[0])-yaw))
        target_dist=float(np.linalg.norm(goal-np.asarray(report_xy)))
        inside=ACTIVE_CONF["minimum_target_distance_m"]<=target_dist<=ACTIVE_CONF["maximum_target_distance_m"]
        cells=[old.cell(p) for p in np.linspace(xy,goal,14)[1:]]
        known=all(0<=c[0]<b.shape[0] and 0<=c[1]<b.shape[1] and evidence[c]<0 for c in cells)
        grid=bool(v67.segment_clear(b,xy,goal))
        live=v70.live_distance(scan,yaw,direction,ACTIVE_CONF["candidate_step_m"])
        turn=abs(theta)<=v67.CONF["heading_rad"] or v73.turn_clear(b,scan,xy,yaw)
        ok=bool(inside and known and grid and live is not None and live>=v67.CONF["minimum_clearance_m"] and turn)
        results.append(dict(label=label,goal=goal.tolist(),target_distance_m=target_dist,known_free=bool(known),grid=grid,
                            live_m=live,turn_clear=bool(turn),theta=theta,eligible=ok))
    eligible=[r for r in results if r["eligible"]]
    return (np.asarray(eligible[0]["goal"]) if eligible else None),results

class ActiveMission(Mission):
    def __init__(self,points,adaptive=True):
        super().__init__(points,adaptive);self.extra_attempted=False;self.capture_count=0
        self.attempts=[]
    def control(self,tick,scan,xy,yaw,vel,observe):
        def limited(view):
            if self.capture_count>=ACTIVE_CONF["max_observations"]:return None
            self.capture_count+=1;return observe(view)
        # Keep inherited scan, verification and return behavior; same 18-render maximum.
        cmd=super().control(tick,scan,xy,yaw,vel,limited if observe is not None and self.capture_count<ACTIVE_CONF["max_observations"] else None)
        # Only use a positive already-observed pose, when no planned station remains.
        # We cannot spend an additional unbounded step or loosen detection quality.
        if (cmd is not None and self.state=="SCAN" and not self.todo and self.confirmed is None and self.reports and not self.extra_attempted
            and ACTIVE_CONF["max_observations"]-self.capture_count>=ACTIVE_CONF["minimum_remaining_observations"]
            and CONF["total_s"]-.1*tick>=ACTIVE_CONF["minimum_remaining_s"]):
            b=map_block(self.tracker.evidence,self.tracker.boundary,self.tracker.offsets)
            r=self.reports[-1]
            goal,choices=candidate_point(self.tracker.evidence,b,scan,xy,yaw,r["estimated_world_xy_m"])
            rec=dict(tick=tick,source_image_sha=r["image_sha"],source_tick=r["tick"],capture_count=self.capture_count,
                     estimated_xy=xy.tolist(),estimated_yaw=yaw,report_xy=r["estimated_world_xy_m"],scan=scan.tolist(),
                     shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),evidence=self.tracker.evidence.tolist(),
                     choices=choices,selected=None if goal is None else goal.tolist())
            self.attempts.append(rec)
            # One decision when evidence already exists; if no validated reachable alternative, abstain.
            self.extra_attempted=True
            self.event(tick,"active_verify_decision",selected=rec["selected"],source_image_sha=r["image_sha"],capture_count=self.capture_count)
            if goal is not None:
                self.station=len(self.points);self.points=np.vstack([self.points,goal]);self.view_idx=0
                self.goto(tick,"NAVIGATE",goal);return np.zeros(3)
        return cmd
