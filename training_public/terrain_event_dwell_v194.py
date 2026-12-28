# SPDX-License-Identifier: Apache-2.0
"""One-stage reserved replanning dwell for actual late incoming support.
Exact known fixture and native state only in simulator, no hardware.
Preserve original release predicate, overall native budget, actual motor cap.
Only local transfer plan deadline changes +5 -> +6 under explicit guard;
the next outgoing swing can be one stage shorter and is NOT prequalified.
"""
import numpy as np
import training_public.terrain_event_transfer_v140 as event
from training_public.terrain_leg_clearance_v130 import RESERVE
from training_public.terrain_touchdown_timing_v193 import wait_grade,stable_other
from training_public.terrain_ssqp_strip_v127 import END

class DwellPlan(event.EventTransferPlan):
    """Inherited continuous foot-path construction and native sample receipts."""
    def __init__(self,*args,**kwargs):
        self.dwell_events=[];self.dwell_native=[]
        super().__init__(*args,**kwargs)
        if self.mode!="sweep_certified_resolved":raise ValueError("requires the original certified resolved event mode")

    def forecast(self,boundary):
        ev=super().forecast(boundary)
        if not ev:return ev
        prior=self.event_map.get(boundary-self.g["GAIT_PERIOD"])
        # No absolute stage, height, or seed special case. Only a consecutive
        # actual prior FL event before its FR successor, not unrelated phases.
        if (self.current_stage<boundary and ev["crossing"]==["FR_foot"] and
            prior and prior["crossing"]==["FL_foot"] and prior["actual_release"] is not None
            and ev["actual_release"] is None and not ev.get("dwell_reserved")):
            ev["dwell_reserved"]=True;ev["reserved_at_stage"]=self.current_stage
            ev["dwell_approved"]=False;ev["dwell_stable"]=True;ev["dwell_history"]=[]
            ev["release"]=boundary+6
            self.dwell_events.append(dict(kind="reserve",stage=self.current_stage,boundary=boundary,
                preceding_actual_release=prior["actual_release"],scheduled_deadline=boundary+6))
        return ev

    def observe_all(self,stage,step,ground,top,side,dist,foot_idx,foot_centers,exact_foot=None,resolutions=None,certificate_values=None):
        super().observe_all(stage,step,ground,top,side,dist,foot_idx,foot_centers,exact_foot,resolutions,certificate_values)
        for b,ev in self.event_map.items():
            if not ev.get("dwell_reserved") or not b-4<=stage<=b+5:continue
            row=dict(stage=stage,step=step,ground=np.asarray(ground).tolist(),top=np.asarray(top).tolist(),side=np.asarray(side).tolist(),
                fr_center=np.asarray(foot_centers[1]).tolist(),incoming_streak=ev["streak"].tolist())
            ev["dwell_history"].append(row)
            if stage==b+5 and ev.get("dwell_approved"):
                row["stable_other"]=stable_other(ground,top,side)
                self.dwell_native.append(row)
                ev["dwell_stable"]&=row["stable_other"]

    def update(self,stage):
        """Same old physical certificate and actual load predicates; explicitly
        reserve +1 stage only for approved measured late FR touchdown.
        """
        self.current_stage=stage
        for boundary,ev in self.event_map.items():
            reserved=ev.get("dwell_reserved",False)
            max_stage=boundary+(6 if reserved else 5)
            if not ev["crossing"] or not boundary<=stage<=max_stage or ev["actual_release"] is not None:continue
            ix=[self.g["foot_names"].index(n) for n in ev["incoming"]]
            support=bool(all(ev["streak"][j]>=3 for j in ix))
            old_clearance=bool(ev["observed"] and all(
                ev["nonfoot_min"][n] is not None and ev["nonfoot_min"][n]>=RESERVE
                and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
                and not ev["unresolved_early"][n] and not ev["side_loaded"][n]
                and (not n.startswith("FL") or (ev["prefix_min"][n] is not None and ev["prefix_min"][n]>=RESERVE))
                for n in ev["crossing"]))
            expected=12*(stage-(boundary-4))
            certified=bool(ev["observed"] and all(
                ev["cert_count"][n]==expected and not ev["cert_invalid"][n]
                and ev["cert_nf"][n] is not None and ev["cert_nf"][n]>=RESERVE
                and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
                and not ev["unresolved_early"][n] and not ev["side_loaded"][n]
                and (not n.startswith("FL") or (ev["cert_prefix"][n] is not None and ev["cert_prefix"][n]>=RESERVE))
                for n in ev["crossing"]))
            clearance=certified;grade=None
            if stage>=boundary+4:
                # For an actual reserved additional stage, every native dwell
                # sample must also maintain three other measured supports.
                dwell_ok=True
                if stage==boundary+6:
                    rows=[x for x in self.dwell_native if x["stage"]==boundary+5]
                    dwell_ok=bool(ev.get("dwell_approved") and ev["dwell_stable"] and len(rows)==12)
                if support and clearance and dwell_ok:
                    ev["release"]=stage;ev["actual_release"]=stage
                    if reserved:self.dwell_events.append(dict(kind="release",stage=stage,boundary=boundary,
                        used_dwell=stage==boundary+6,actual_streak=ev["streak"].tolist(),stable_dwell=dwell_ok))
                elif stage==boundary+5:
                    if reserved:
                        grade=wait_grade(ev["dwell_history"],clearance,int(ev["streak"][2]),event.X1,event.EROSION)
                        if grade["admitted"] and not support:
                            ev["dwell_approved"]=True
                            self.dwell_events.append(dict(kind="wait",stage=stage,boundary=boundary,grade=grade))
                        else:self.rejected=True
                    else:self.rejected=True
                elif stage==boundary+6:self.rejected=True
            self.receipts.append(dict(stage=stage,boundary=boundary,crossing=ev["crossing"],incoming=ev["incoming"],
                support=support,streak=ev["streak"].tolist(),prefix_min=dict(ev["prefix_min"]),nonfoot_min=dict(ev["nonfoot_min"]),
                edge_exact_min=dict(ev["edge_min"]),early_penetration=dict(ev["early_penetration"]),unresolved_early=dict(ev["unresolved_early"]),
                side_loaded=dict(ev["side_loaded"]),clearance=clearance,scheduled_release=ev["release"],actual_release=ev["actual_release"],
                rejected=self.rejected,old_clearance=old_clearance,certified_clearance=certified,cert_nf=dict(ev["cert_nf"]),
                cert_prefix=dict(ev["cert_prefix"]),cert_count=dict(ev["cert_count"]),cert_invalid=dict(ev["cert_invalid"]),cert_expected=expected,
                dwell_reserved=reserved,dwell_approved=ev.get("dwell_approved",False),grade=grade,dwell_stable=ev.get("dwell_stable",True)))
        # Do not call the old event-level deadline logic a second time.
        event.StripPlan.update(self,stage)
