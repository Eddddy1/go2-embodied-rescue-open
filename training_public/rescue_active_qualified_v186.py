# SPDX-License-Identifier: Apache-2.0
"""Pre-holdout active-view admission revision.

Development A produced a correct dual report in a blocked-station case but
failed the unchanged return deadline. B separates optical active verification
from unresolved navigation recovery: all originally planned station arrivals
must have been declared by the runtime before one extra optical waypoint can
be attempted. No simulated truth is consulted; prior survey and return caps,
physical evaluator and image gate are unchanged.
"""
import numpy as np
from training_public.rescue_active_v185 import VisibilityMission


class QualifiedVisibilityMission(VisibilityMission):
    def __init__(self,points):
        super().__init__(points)
        self.planned_stations=len(points)
        self.survey_admission_checked=False

    def control(self,tick,scan,xy,yaw,vel,observe):
        # Only called once final planned station is in SCAN, after the base
        # runtime recorded its arrival. self.arrivals is the *estimated* arrival
        # watcher, not the evaluator's actual-station qualification receipt.
        if (self.state=="SCAN" and not self.todo and self.extra_station is None
            and not self.survey_admission_checked):
            self.survey_admission_checked=True
            admitted=set(self.arrivals)==set(range(self.planned_stations))
            if not admitted:
                self.extra_attempted=True
                self.event(tick,"active_survey_admission_failed",estimated_arrivals=sorted(set(self.arrivals)),
                           required=self.planned_stations)
        return super().control(tick,scan,xy,yaw,vel,observe)
