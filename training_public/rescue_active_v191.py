# SPDX-License-Identifier: Apache-2.0
"""One bounded pre-holdout revision: observation-budget deferral.

v190 frozen B sometimes acquired the first valid target at its 18th image,
making a distinct viewpoint impossible within the original observation cap.
Do not move or shorten the earlier station dwell to gain time: when the first
three camera observations produced no accepted target anywhere, defer the
second rendering cycle while keeping the exact original scan state, clock,
map updates and zero translation. Keep repeat views when target evidence
already exists. One extra B waypoint is allowed only when B's existing
estimated-arrival, map, time, optical and uncertainty gates permit it.
"""
from training_public.rescue_active_qualified_v186 import QualifiedVisibilityMission
from training_public.rescue_active_v185 import ACTIVE,target_hypothesis
from training_public.rescue_task_v182 import CONF

BUDGET_REVISION=dict(defer_after_views=3,earlier_station_only=True,only_without_any_accepted_report=True,
    preserve_scan_dwell=True,allow_one_final_expiry_handoff=True)


class CandidateMission(QualifiedVisibilityMission):
    def __init__(self,points):
        super().__init__(points)
        self.final_expiry_handoff=False

    def next_station(self,tick):
        # A first valid report can arrive on the very last SCAN tick. Parent
        # Mission.control would enter RETURN before its active-view hook sees
        # the accepted report. Keep SCAN for that control invocation once so
        # the unchanged parent's B decision checks may run immediately.
        if (self.state=="SCAN" and not self.todo and self.extra_station is None and
            not self.final_expiry_handoff and not self.extra_attempted and self.confirmed is None and
            set(self.arrivals)==set(range(self.planned_stations)) and self.view_idx>=3 and
            ACTIVE["max_observations"]-self.capture_count>=ACTIVE["min_remaining_images"] and
            CONF["total_s"]-.1*tick>=ACTIVE["min_remaining_s"] and
            target_hypothesis(self.reports,self.station) is not None):
            self.final_expiry_handoff=True
            self.event(tick,"budget_final_expiry_handoff",capture_count=self.capture_count,station=self.station)
            return
        return super().next_station(tick)

    def control(self,tick,scan,xy,yaw,vel,observe):
        # The scan dwell and trajectory before the extra viewpoint are not
        # shortened. Skip only costly redundant render calls at prior planned
        # stations; keep processing the real LiDAR and zero command. With no
        # accepted target, these images are reserved, not treated as negatives.
        if (self.state=="SCAN" and self.todo and self.extra_station is None and
            not self.reports and self.view_idx>=BUDGET_REVISION["defer_after_views"] and
            observe is not None and tick>self.enter and self.last_scan_tick!=tick):
            self.event(tick,"budget_render_deferred",station=self.station,capture_count=self.capture_count)
            observe=None
        return super().control(tick,scan,xy,yaw,vel,observe)
